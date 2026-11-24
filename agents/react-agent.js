/**
 * ReAct：基于 LangChain createAgent，由框架驱动「思考 → 调用工具 → 观察 → 再思考」循环。
 * 运行：cd agents && npm install && npm run react
 */
import { createAgent, tool } from 'langchain';
import * as z from 'zod';
import { createChatModel, invokeConfig, isMain, printResult } from './llm.js';

// 工具由 LLM 自主决定是否调用；这里用本地数据占位，可替换为真实 API
const getWeather = tool(
    async ({ city }) => ({ city, temperature: 12, rainy: true, advice: '建议带伞' }),
    {
        name: 'get_weather',
        description: '查询指定城市当前天气与出行建议',
        schema: z.object({ city: z.string().describe('城市名称') })
    }
);

const getCurrentTime = tool(
    async () => new Date().toLocaleString('zh-CN'),
    { name: 'get_current_time', description: '获取当前日期和时间', schema: z.object({}) }
);

const agent = createAgent({
    model: createChatModel(),
    tools: [getWeather, getCurrentTime],
    systemPrompt: '你是 ReAct Agent。遇到需要事实信息的问题，先思考，再调用合适工具，依据观察结果继续推理，直到能回答。用中文回答。'
});

export async function runReAct(question = '今天北京天气如何？需要带伞吗？') {
    return agent.invoke({ messages: [{ role: 'user', content: question }] }, invokeConfig());
}

if (isMain(import.meta.url)) {
    printResult('ReAct Agent', await runReAct());
}
