/**
 * Tool-Using Agent：LLM 自主从工具集中选择并传参执行，工具调用由 LangChain 负责。
 * 运行：cd agents && npm run tool
 */
import { createAgent, tool } from 'langchain';
import * as z from 'zod';
import { createChatModel, invokeConfig, isMain, printResult } from './llm.js';

const calculator = tool(
    async ({ expression }) => {
        // 白名单校验，避免执行任意代码
        if (!/^[\d+\-*/().\s]+$/.test(expression)) throw new Error('表达式包含非法字符');
        return String(Function(`"use strict";return (${expression})`)());
    },
    {
        name: 'calculator',
        description: '计算四则运算表达式，如 (12 + 8) * 3',
        schema: z.object({ expression: z.string().describe('合法的算术表达式') })
    }
);

const getCurrentTime = tool(
    async () => new Date().toLocaleString('zh-CN'),
    { name: 'get_current_time', description: '获取当前日期和时间', schema: z.object({}) }
);

const orders = { 'A1001': '运输中', 'A1002': '已签收' };
const queryOrder = tool(
    async ({ orderId }) => `订单 ${orderId} 状态：${orders[orderId] ?? '未找到'}`,
    {
        name: 'query_order',
        description: '按订单号查询订单状态',
        schema: z.object({ orderId: z.string().describe('订单号') })
    }
);

const agent = createAgent({
    model: createChatModel(),
    tools: [calculator, getCurrentTime, queryOrder],
    systemPrompt: '你是工具使用 Agent。根据问题自主选择工具，一次可调用多个工具；工具结果返回后再组织中文回答。'
});

export async function runToolUsing(question = '算一下 (12 + 8) * 3，查订单 A1001 状态，并告诉我现在几点') {
    return agent.invoke({ messages: [{ role: 'user', content: question }] }, invokeConfig());
}

if (isMain(import.meta.url)) {
    printResult('Tool-Using Agent', await runToolUsing());
}
