/**
 * Router / Handoff：路由 Agent 用结构化输出分类，再把请求转交给对应的专业 Agent。
 * 运行：cd agents && npm run router
 */
import { createAgent, tool } from 'langchain';
import * as z from 'zod';
import { createChatModel, invokeConfig, isMain, lastText } from './llm.js';

const router = createAgent({
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是客服总入口的路由器。只根据用户输入判断意图：订单/退款/产品咨询/其他，不要回答问题。',
    responseFormat: z.object({
        route: z.enum(['order', 'refund', 'product', 'human']).describe('目标 Agent：human 表示转人工')
    })
});

const queryOrder = tool(
    async ({ orderId }) => `订单 ${orderId} 状态：运输中，预计 2 天送达`,
    {
        name: 'query_order',
        description: '查询订单物流状态',
        schema: z.object({ orderId: z.string().describe('订单号') })
    }
);

const specialists = {
    order: createAgent({ model: createChatModel(), tools: [queryOrder], systemPrompt: '你是订单 Agent，负责查询订单与物流。' }),
    refund: createAgent({ model: createChatModel(), tools: [], systemPrompt: '你是退款 Agent，负责说明退款流程与时效。' }),
    product: createAgent({ model: createChatModel(), tools: [], systemPrompt: '你是产品咨询 Agent，负责介绍产品规格与选型。' })
};

export async function runRouter(request = '我的订单 A1001 到哪了？') {
    const classified = await router.invoke({ messages: [{ role: 'user', content: request }] }, invokeConfig());
    const route = classified.structuredResponse?.route ?? 'human';

    if (route === 'human') return `路由结果：${route}\n未识别意图 → 转人工客服`;

    const result = await specialists[route].invoke({ messages: [{ role: 'user', content: request }] }, invokeConfig());
    return `路由结果：${route}\n${lastText(result)}`;
}

if (isMain(import.meta.url)) {
    console.log('\n=== Router / Handoff Agent ===');
    console.log(await runRouter());
}
