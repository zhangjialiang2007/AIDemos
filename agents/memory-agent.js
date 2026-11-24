/**
 * Memory Agent：checkpointer + thread_id 维护短期对话记忆；工具读写 Map 模拟长期偏好记忆。
 * 运行：cd agents && npm run memory
 */
import { createAgent, tool } from 'langchain';
import { MemorySaver } from '@langchain/langgraph';
import * as z from 'zod';
import { createChatModel, invokeConfig, isMain, printResult } from './llm.js';

const longTerm = new Map(); // 进程内长期记忆；生产环境可替换为 Redis / 数据库

const savePreference = tool(
    async ({ key, value }) => {
        longTerm.set(key, value);
        return `已记住 ${key}=${value}`;
    },
    {
        name: 'save_preference',
        description: '把用户偏好写入长期记忆',
        schema: z.object({
            key: z.string().describe('偏好名称，如 favoriteCity'),
            value: z.string().describe('偏好值')
        })
    }
);

const getPreference = tool(
    async ({ key }) => key
        ? (longTerm.get(key) ?? `未记住 ${key}`)
        : (longTerm.size ? JSON.stringify(Object.fromEntries(longTerm)) : '暂无长期记忆'),
    {
        name: 'get_preference',
        description: '从长期记忆读取用户偏好，key 为空时列出全部',
        schema: z.object({ key: z.string().default('').describe('偏好名称') })
    }
);

const agent = createAgent({
    model: createChatModel(),
    tools: [savePreference, getPreference],
    checkpointer: new MemorySaver(),
    systemPrompt: '你是记忆管理 Agent。对话上下文由 checkpointer 自动维护；用户明确说“记住”时调用 save_preference，询问既往信息时调用 get_preference。'
});

export async function runMemory() {
    // 同一 thread_id 表示同一段会话，跨 invoke 保留短期记忆
    const config = invokeConfig(`memory-demo-${Date.now()}`);

    await agent.invoke({ messages: [{ role: 'user', content: '记住：我常去的城市是杭州，口味偏辣。' }] }, config);
    await agent.invoke({ messages: [{ role: 'user', content: '我上周说过想整理周报。' }] }, config);
    return agent.invoke({
        messages: [{ role: 'user', content: '我常去的城市是哪里？口味呢？刚才还说要做什么？' }]
    }, config);
}

if (isMain(import.meta.url)) {
    printResult('Memory Agent', await runMemory());
}
