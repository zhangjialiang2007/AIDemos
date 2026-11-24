/**
 * Plan-and-Execute：Planner Agent 用结构化输出拆解任务，Executor Agent 持工具逐步执行，失败时重规划。
 * 运行：cd agents && npm run plan
 */
import { createAgent, tool } from 'langchain';
import * as z from 'zod';
import { createChatModel, invokeConfig, isMain, lastText } from './llm.js';

const lookupMaterial = tool(
    async ({ topic }) => `关于「${topic}」的公开资料：市场规模约 100 亿元，年增长 20%，主要厂商 3 家。`,
    {
        name: 'lookup_material',
        description: '按主题检索素材数据',
        schema: z.object({ topic: z.string().describe('要检索的主题') })
    }
);

const planner = createAgent({
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是规划器。把用户目标拆成 2-4 个具体可执行步骤，只输出步骤，不执行任务。',
    responseFormat: z.object({ steps: z.array(z.string()).describe('按顺序执行的步骤') })
});

const executor = createAgent({
    model: createChatModel(),
    tools: [lookupMaterial],
    systemPrompt: '你是执行器。每次只完成当前步骤，必须使用工具获取事实。若无法完成，输出以 FAIL 开头的说明。'
});

export async function runPlanAndExecute(goal = '写一份 AI Agent 行业调研报告') {
    for (let attempt = 1; attempt <= 2; attempt++) {
        const planned = await planner.invoke(
            { messages: [{ role: 'user', content: `目标：${goal}` }] },
            invokeConfig()
        );
        const steps = planned.structuredResponse?.steps ?? [];
        console.log(`第${attempt}次规划:`, steps.join(' → '));

        const outputs = [];
        let failed = false;
        for (const step of steps) {
            const result = await executor.invoke(
                { messages: [{ role: 'user', content: `请执行步骤：${step}` }] },
                invokeConfig()
            );
            const text = lastText(result);
            outputs.push(`  ${step}: ${text}`);
            if (text.startsWith('FAIL')) { failed = true; break; }
        }
        if (!failed) return `计划：\n${steps.map(s => `- ${s}`).join('\n')}\n\n执行结果：\n${outputs.join('\n')}`;
    }
    return '两次规划后仍未能完成全部步骤。';
}

if (isMain(import.meta.url)) {
    console.log('\n=== Plan-and-Execute Agent ===');
    console.log(await runPlanAndExecute());
}
