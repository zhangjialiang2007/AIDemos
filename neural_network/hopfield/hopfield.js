/**
 * 霍普菲尔德网络类（离散型）
 * 核心功能：存储记忆 + 联想记忆（修复残缺/噪声输入）
 * 神经元状态：1（激活）/-1（未激活）
 */
class HopfieldNetwork {
  constructor(neuronCount) {
    this.neuronCount = neuronCount; // 神经元数量（记忆的维度）
    this.weights = this.initWeights(); // 权重矩阵（n×n）
  }

  // 初始化权重矩阵：n×n，对角线为0（自己不连接自己）
  initWeights() {
    const weights = Array(this.neuronCount)
      .fill()
      .map(() => Array(this.neuronCount).fill(0));
    return weights;
  }

  /**
   * 存储记忆（核心：用赫布法则更新权重）
   * @param {Array} memories - 要存储的记忆列表（每个记忆是1/-1的数组）
   */
  storeMemories(memories) {
    for (const memory of memories) {
      // 赫布法则：权重 += 记忆[i] × 记忆[j]（i≠j）
      for (let i = 0; i < this.neuronCount; i++) {
        for (let j = 0; j < this.neuronCount; j++) {
          if (i !== j) { // 对角线保持0
            this.weights[i][j] += memory[i] * memory[j];
          }
        }
      }
    }
    // 权重归一化（可选，避免数值过大）
    const scale = 1 / this.neuronCount;
    for (let i = 0; i < this.neuronCount; i++) {
      for (let j = 0; j < this.neuronCount; j++) {
        this.weights[i][j] *= scale;
      }
    }
    console.log("存储记忆后的权重矩阵：");
    console.table(this.weights);
  }

  /**
   * 联想记忆（修复残缺输入）
   * @param {Array} input - 输入向量（1/-1，可带噪声）
   * @param {number} maxIter - 最大迭代次数（防止无限循环）
   * @returns {Array} 修复后的记忆（稳定状态）
   */
  recallMemory(input, maxIter = 10) {
    let currentState = [...input]; // 初始状态 = 输入
    let iter = 0;

    while (iter < maxIter) {
      const newState = [...currentState];
      // 逐个更新神经元状态（异步更新：用当前状态算所有新状态）
      for (let i = 0; i < this.neuronCount; i++) {
        let sum = 0;
        // 计算所有其他神经元对当前神经元的加权和
        for (let j = 0; j < this.neuronCount; j++) {
          if (i !== j) {
            sum += this.weights[i][j] * currentState[j];
          }
        }
        // 状态更新规则：sum>0→1，sum≤0→-1
        newState[i] = sum > 0 ? 1 : -1;
      }

      // 检查是否达到稳定状态（新旧状态一致）
      if (JSON.stringify(currentState) === JSON.stringify(newState)) {
        console.log(`迭代${iter+1}次后达到稳定状态`);
        break;
      }

      currentState = newState;
      iter++;
      console.log(`迭代${iter}次，当前状态：${currentState}`);
    }

    return currentState;
  }

  // 辅助：给输入加噪声（模拟残缺/模糊的记忆）
  addNoise(input, noiseRate = 0.2) {
    const noisyInput = [...input];
    for (let i = 0; i < noisyInput.length; i++) {
      // 按噪声率翻转状态（1→-1 或 -1→1）
      if (Math.random() < noiseRate) {
        noisyInput[i] = -noisyInput[i];
      }
    }
    return noisyInput;
  }
}

export function demo() {
    // --------------------------
    // 测试：霍普菲尔德网络的联想记忆功能
    // --------------------------
    // 1. 初始化网络：4个神经元（记忆是4维向量）
    const hn = new HopfieldNetwork(4);

    // 2. 定义要存储的2个记忆（1/-1表示）
    const memories = [
    [1, 1, -1, -1], // 记忆A
    [-1, -1, 1, 1]  // 记忆B
    ];
    console.log("要存储的记忆：");
    console.log("记忆A：", memories[0]);
    console.log("记忆B：", memories[1]);
    hn.storeMemories(memories);

    // 3. 测试1：用记忆A的噪声版本，测试联想记忆
    const originalA = memories[0];
    const noisyA = hn.addNoise(originalA, 0.25); // 加25%噪声
    console.log("\n===== 测试1：修复记忆A的噪声版本 =====");
    console.log("原始记忆A：", originalA);
    console.log("加噪声后的输入：", noisyA);
    const recalledA = hn.recallMemory(noisyA);
    console.log("修复后的记忆：", recalledA);

    // 4. 测试2：用记忆B的噪声版本，测试联想记忆
    const originalB = memories[1];
    const noisyB = hn.addNoise(originalB, 0.25); // 加25%噪声
    console.log("\n===== 测试2：修复记忆B的噪声版本 =====");
    console.log("原始记忆B：", originalB);
    console.log("加噪声后的输入：", noisyB);
    const recalledB = hn.recallMemory(noisyB);
    console.log("修复后的记忆：", recalledB);

    // 5. 测试3：用完全陌生的输入，看网络收敛到哪个记忆
    const randomInput = [1, -1, 1, -1];
    console.log("\n===== 测试3：陌生输入的收敛 =====");
    console.log("陌生输入：", randomInput);
    const recalledRandom = hn.recallMemory(randomInput);
    console.log("收敛到的记忆：", recalledRandom);
}