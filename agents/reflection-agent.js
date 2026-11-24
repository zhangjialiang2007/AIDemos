/**
 * Reflection：写作 Agent 与审稿 Agent 分离，审稿用结构化输出给出 pass/issues，驱动多轮重写。
 * 运行：cd agents && npm run reflection
 */
import { createAgent } from 'langchain';
import * as z from 'zod';
import { createChatModel, invokeConfig, isMain, lastText } from './llm.js';

const writer = createAgent({
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是营销文案写作 Agent。语言专业、简洁、面向企业客户；收到审稿意见时逐条修正。'
});

const critic = createAgent({
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是严格审稿 Agent。检查禁用词「绝对、第一、包治」和语气是否专业。无问题时 pass=true，否则列出具体问题。',
    responseFormat: z.object({
        pass: z.boolean().describe('是否通过审稿'),
        issues: z.array(z.string()).describe('需要修改的具体问题')
    })
});

export async function runReflection(topic = '面向企业的智能客服产品') {
    let feedback = '';
    let draft = '';

    for (let round = 1; round <= 3; round++) {
        const written = await writer.invoke({
            messages: [{ role: 'user', content: `为「${topic}」写一段营销文案。${feedback ? `请根据审稿意见修改：${feedback}` : ''}` }]
        }, invokeConfig());
        draft = lastText(written);

        const reviewed = await critic.invoke({
            messages: [{ role: 'user', content: `请审稿以下文案：\n${draft}` }]
        }, invokeConfig());
        const review = reviewed.structuredResponse;
        console.log(`第${round}轮：${draft}`);

        if (review?.pass) {
            console.log('自检通过');
            return draft;
        }
        feedback = review?.issues?.join('；') ?? '请提升专业性与合规性';
        console.log(`  问题：${feedback} → 触发重写`);
    }
    return draft;
}

if (isMain(import.meta.url)) {
    console.log('\n=== Reflection Agent ===');
    console.log(await runReflection());
}
