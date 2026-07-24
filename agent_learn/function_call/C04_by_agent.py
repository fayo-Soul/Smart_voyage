from langchain.agents import initialize_agent, AgentType
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

from agent_learn.config import Config

conf = Config()


# todo: 第一步：定义工具函数
@tool
def add(a: int, b: int) -> int:
    """
    将数字a与数字b相加
    Args:
        a: 第一个数字
        b: 第二个数字
    """
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """
    将数字a与数字b相乘
    Args:
        a: 第一个数字
        b: 第二个数字
    """
    return a * b

# 加载工具
tools = [add, multiply]

# todo: 第二步：初始化模型
llm = ChatOpenAI(base_url=conf.base_url,
                 api_key=conf.api_key,
                 model=conf.model_name,
                 temperature=0.1)

# todo: 第三步：创建Agent
# todo: 第三步：创建Agent
agent = initialize_agent(
    # 工具
    tools,
    # 大模型
    llm,
    # 对话型（有角色）-零样本-基于REACT的Agent类型
    # REACT包含短期记忆：上一轮循环的结果给到下一轮
    AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    # 打印详情
    verbose=True,
    # 设置早停
    # max_iterations=10,  # 1. 限制最多10步
    # max_execution_time=30.0  # 总执行时间超过30秒则停止
)

# todo: 第四步：调用Agent
query = "2+1*15+200等于多少？"
result = agent.invoke(query)
print(f'result: {result["output"]}')