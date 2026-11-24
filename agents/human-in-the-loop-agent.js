/**
 * Human-in-the-loop：官方 humanInTheLoopMiddleware 在 send_sms 前中断，人工 approve/reject/edit 后用 Command 恢复。
 * 运行：cd agents && npm run hitl
 */
import { createAgent, humanInTheLoopMiddleware, tool } from 'langchain';
import { Command, MemorySaver } from '@langchain/langgraph';
import * as z from 'zod';
import { config, createChatModel, invokeConfig, isMain, printResult } from './llm.js';

const sentMessages = [];
const sendSms = tool(
    async ({ phone, content }) => {
        sentMessages.push({ phone, content });
        return `短信已发送给 ${phone}`;
    },
    {
        name: 'send_sms',
        description: '向指定手机号发送营销短信（高风险操作，需人工审批）',
        schema: z.object({
            phone: z.string().describe('手机号'),
            content: z.string().describe('短信正文')
        })
    }
);

const agent = createAgent({
    model: createChatModel(),
    tools: [sendSms],
    checkpointer: new MemorySaver(), // HITL 必需：中断后恢复执行依赖检查点
    middleware: [
        humanInTheLoopMiddleware({
            interruptOn: { send_sms: { allowedDecisions: ['approve', 'reject', 'edit'] } }
        })
    ],
    systemPrompt: '你是营销短信助手。只有用户明确要求发送时才调用 send_sms，发送前必须接受人工审批。'
});

export async function runHitl(request = '给 13800000000 发送营销短信：限时免费领取，保证有效') {
    const configWithThread = invokeConfig(`hitl-demo-${Date.now()}`);
    let result = await agent.invoke({ messages: [{ role: 'user', content: request }] }, configWithThread);

    while (result.__interrupt__?.length) {
        const { actionRequests } = result.__interrupt__[0].value;
        console.log('等待人工审批：', JSON.stringify(actionRequests));

        // 这里对接真实审批系统（OA / 飞书）；默认读取配置，空值视为 approve
        const decision = (config.hitlDecision || 'approve').toLowerCase();
        const decisions = actionRequests.map(action => {
            if (decision === 'reject') {
                return { type: 'reject', message: '人工驳回：请删除夸大宣传后重新提交。' };
            }
            if (decision === 'edit') {
                return {
                    type: 'edit',
                    editedAction: { name: action.name, args: { ...action.args, content: '活动详情请咨询客服，具体规则以页面说明为准。' } }
                };
            }
            return { type: 'approve' };
        });

        result = await agent.invoke(new Command({ resume: { decisions } }), configWithThread);
    }
    return result;
}

if (isMain(import.meta.url)) {
    printResult('Human-in-the-loop Agent', await runHitl());
}
