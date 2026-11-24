/**
 * Multi-Agent：调研/配图/写作/汇总四个独立 Agent 分工，独立角色并行、依赖角色串行。
 * 运行：cd agents && npm run multi
 */
import { createAgent } from 'langchain';
import { createChatModel, invokeConfig, isMain, lastText } from './llm.js';

const researcher = createAgent({
    name: 'researcher',
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是调研 Agent。给出主题的市场规模、增长率和主要玩家，用 3 个要点回答。'
});

const imagePrompter = createAgent({
    name: 'image_prompter',
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是配图提示词 Agent。为推文生成一段中文视觉描述：风格、主色、构图。'
});

const writer = createAgent({
    name: 'writer',
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是文案 Agent。根据调研要点和配图建议撰写一篇简短推文。'
});

const aggregator = createAgent({
    name: 'aggregator',
    model: createChatModel(),
    tools: [],
    systemPrompt: '你是汇总 Agent。把推文、调研要点和配图建议整理为最终交付物，结构清晰。'
});

async function ask(agent, prompt) {
    const result = await agent.invoke({ messages: [{ role: 'user', content: prompt }] }, invokeConfig());
    return lastText(result);
}

export async function runMultiAgent(topic = 'AI Agent 行业趋势') {
    // 调研与配图互不依赖，并行执行
    const [research, imagePrompt] = await Promise.all([
        ask(researcher, `调研主题：${topic}`),
        ask(imagePrompter, `为主题「${topic}」生成配图提示词`)
    ]);

    const draft = await ask(writer, `根据以下资料写一篇推文：\n调研要点：${research}\n配图建议：${imagePrompt}`);
    return ask(aggregator, `请汇总以下产出：\n推文：${draft}\n调研要点：${research}\n配图建议：${imagePrompt}`);
}

if (isMain(import.meta.url)) {
    console.log('\n=== Multi-Agent ===');
    console.log(await runMultiAgent());
}
