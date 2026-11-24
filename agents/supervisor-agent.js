/**
 * Supervisor：总管 Agent 把子 Agent 包装成工具来派活，收结果后按规则质检，不达标带意见重新委派。
 * 运行：cd agents && npm run supervisor
 */
import { createAgent, tool } from 'langchain';
import * as z from 'zod';
import { createChatModel, invokeConfig, isMain, lastText } from './llm.js';

const researcher = createAgent({
    name: 'researcher',
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是调研 Agent。针对任务给出竞品名称与简要分析，必须包含“竞品”二字。'
});

const writer = createAgent({
    name: 'writer',
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是文案 Agent。撰写方案时必须附带预算表，必须包含“预算表”三个字。'
});

// 把子 Agent 封装为工具，Supervisor 通过工具调用实现派活与重派
const delegateResearch = tool(
    async ({ task }) => lastText(await researcher.invoke({ messages: [{ role: 'user', content: task }] }, invokeConfig())),
    {
        name: 'delegate_research',
        description: '把调研任务委派给调研 Agent，返回调研结果',
        schema: z.object({ task: z.string().describe('具体调研任务') })
    }
);

const delegateWriting = tool(
    async ({ task }) => lastText(await writer.invoke({ messages: [{ role: 'user', content: task }] }, invokeConfig())),
    {
        name: 'delegate_writing',
        description: '把写作任务委派给文案 Agent，返回文案与预算表',
        schema: z.object({ task: z.string().describe('具体写作任务') })
    }
);

const supervisor = createAgent({
    model: createChatModel(),
    tools: [delegateResearch, delegateWriting],
    systemPrompt: [
        '你是项目总管，负责派活、收结果、质检。',
        '流程：先用 delegate_research 调研，再用 delegate_writing 写方案。',
        '质检规则：调研结果必须包含“竞品”，文案必须包含“预算表”。',
        '任一项不达标，就带着明确修改意见重新调用对应工具，最多重试 2 次。',
        '全部达标后输出最终汇总。'
    ].join('\n')
});

export async function runSupervisor(goal = '新一代智能客服') {
    return lastText(await supervisor.invoke({
        messages: [{ role: 'user', content: `项目目标：${goal}。请完成调研与方案撰写。` }]
    }, invokeConfig()));
}

if (isMain(import.meta.url)) {
    console.log('\n=== Supervisor Agent ===');
    console.log(await runSupervisor());
}
