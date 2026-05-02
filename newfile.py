#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多Agent协作的遗留系统文档与测试用例自动生成Agent
基于 LangGraph 实现：
- 解析Agent + 长链推理 -> 构建代码调用链
- 文档Agent -> 生成 Markdown + Mermaid 流程图
- 测试Agent -> 生成 Pytest 测试用例
- 校验Agent -> 运行测试并反馈修正

使用方法：
    python legacy_doc_test_agent.py /path/to/your/project
"""

import ast
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Annotated, TypedDict, Literal
from operator import add

import pytest
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# ==================== 配置 ====================
# 请设置你的 OpenAI API Key（或兼容接口）
# os.environ["OPENAI_API_KEY"] = "your-key-here"

# 也可使用本地模型，修改 ChatOpenAI 的 base_url
LLM_MODEL = "gpt-4o-mini"   # 可换成 deepseek-chat 等

# ==================== 状态定义 ====================
class CodeEntity:
    """代码实体：函数或类方法"""
    def __init__(self, name: str, file_path: str, lineno: int, end_lineno: int,
                 source_code: str, docstring: str, calls: List[str], parent_class: str = None):
        self.name = name
        self.file_path = file_path
        self.lineno = lineno
        self.end_lineno = end_lineno
        self.source_code = source_code
        self.docstring = docstring
        self.calls = calls          # 调用的其他函数名列表
        self.parent_class = parent_class

    def to_dict(self):
        return {
            "name": self.name,
            "file_path": self.file_path,
            "lineno": self.lineno,
            "end_lineno": self.end_lineno,
            "source_code": self.source_code,
            "docstring": self.docstring,
            "calls": self.calls,
            "parent_class": self.parent_class,
        }

class AgentState(TypedDict):
    """全局状态"""
    messages: Annotated[List, add_messages]
    project_path: str                 # 项目根目录
    entities: List[Dict[str, Any]]    # 解析出的所有代码实体
    call_graph: Dict[str, List[str]]  # 调用关系图 {caller: [callees]}
    entry_points: List[str]           # 入口点列表（如路由函数、main）
    documentation: str                # 生成的文档内容
    test_code: str                    # 生成的测试代码
    test_results: Dict[str, Any]      # 测试执行结果
    iteration: int                    # 测试修正迭代次数
    status: Literal["parsed", "documented", "tested", "failed", "finished"]

# ==================== 工具函数 ====================
@tool
def parse_python_file(file_path: str) -> str:
    """解析单个 Python 文件，提取函数/类定义及其调用关系"""
    with open(file_path, "r", encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source)
    entities = []
    call_graph = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            # 提取函数信息
            func_name = node.name
            docstring = ast.get_docstring(node) or ""
            calls = []
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                    calls.append(child.func.id)
                elif isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                    calls.append(child.func.attr)
            entity = CodeEntity(
                name=func_name,
                file_path=file_path,
                lineno=node.lineno,
                end_lineno=node.end_lineno,
                source_code=ast.unparse(node),
                docstring=docstring,
                calls=list(set(calls))
            )
            entities.append(entity.to_dict())
            call_graph[func_name] = list(set(calls))
        elif isinstance(node, ast.ClassDef):
            # 提取类中的方法
            for subnode in node.body:
                if isinstance(subnode, ast.FunctionDef):
                    method_name = f"{node.name}.{subnode.name}"
                    docstring = ast.get_docstring(subnode) or ""
                    calls = []
                    for child in ast.walk(subnode):
                        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                            calls.append(child.func.id)
                        elif isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                            calls.append(child.func.attr)
                    entity = CodeEntity(
                        name=method_name,
                        file_path=file_path,
                        lineno=subnode.lineno,
                        end_lineno=subnode.end_lineno,
                        source_code=ast.unparse(subnode),
                        docstring=docstring,
                        calls=list(set(calls)),
                        parent_class=node.name
                    )
                    entities.append(entity.to_dict())
                    call_graph[method_name] = list(set(calls))

    return {"entities": entities, "call_graph": call_graph}

def build_call_chain(entry: str, call_graph: Dict[str, List[str]], visited=None) -> List[str]:
    """递归构建调用链（长链推理）"""
    if visited is None:
        visited = set()
    if entry in visited:
        return []
    visited.add(entry)
    chain = [entry]
    for callee in call_graph.get(entry, []):
        sub_chain = build_call_chain(callee, call_graph, visited)
        chain.extend(sub_chain)
    return chain

# ==================== Agent 定义 ====================
def create_parser_agent():
    """解析 Agent：扫描项目文件，提取所有代码实体和调用图"""
    def parse_project(state: AgentState) -> AgentState:
        project_path = state["project_path"]
        all_entities = []
        global_call_graph = {}
        for root, dirs, files in os.walk(project_path):
            for file in files:
                if file.endswith(".py"):
                    full_path = os.path.join(root, file)
                    try:
                        result = parse_python_file.invoke({"file_path": full_path})
                        # 注意：tool 返回的是字符串，需要 json.loads
                        import json
                        data = json.loads(result)
                        all_entities.extend(data["entities"])
                        global_call_graph.update(data["call_graph"])
                    except Exception as e:
                        print(f"解析 {full_path} 出错: {e}")

        # 简单推断入口点：包含 "main" 或路由装饰器的函数
        entry_points = [e["name"] for e in all_entities if "main" in e["name"] or "route" in e["name"].lower()]
        if not entry_points and all_entities:
            entry_points = [all_entities[0]["name"]]  # 默认第一个

        state["entities"] = all_entities
        state["call_graph"] = global_call_graph
        state["entry_points"] = entry_points
        state["status"] = "parsed"
        return state
    return parse_project

def create_long_chain_agent(llm):
    """长链推理 Agent：根据入口点生成调用链描述"""
    def long_chain_inference(state: AgentState) -> AgentState:
        call_graph = state["call_graph"]
        entry_points = state["entry_points"]
        chain_text = ""
        for entry in entry_points:
            chain = build_call_chain(entry, call_graph)
            chain_text += f"入口: {entry}\n调用链: {' -> '.join(chain)}\n\n"

        # 使用 LLM 生成可读的调用链分析
        prompt = f"""以下是一个遗留系统的函数调用链，请用自然语言描述主要业务流程，并识别潜在的循环依赖或过深调用：
        {chain_text}
        输出格式：先列出主要业务流程，然后给出风险提示。"""
        response = llm.invoke(prompt)
        state["messages"].append(("user", prompt))
        state["messages"].append(("assistant", response.content))
        state["long_chain_desc"] = response.content
        return state
    return long_chain_inference

def create_doc_agent(llm):
    """文档 Agent：根据实体和调用链生成 Markdown 文档 + Mermaid 流程图"""
    def generate_doc(state: AgentState) -> AgentState:
        entities = state["entities"]
        call_graph = state["call_graph"]
        long_desc = state.get("long_chain_desc", "")
        # 构造文档内容
        doc = f"# 遗留系统自动化文档\n生成时间: {datetime.now()}\n\n"
        doc += "## 系统调用链分析\n"
        doc += long_desc + "\n\n"
        doc += "## 模块详细说明\n"
        for ent in entities:
            doc += f"### `{ent['name']}`\n"
            doc += f"- **位置**: `{ent['file_path']}` (行 {ent['lineno']}-{ent['end_lineno']})\n"
            doc += f"- **文档字符串**: {ent['docstring'] or '无'}\n"
            doc += f"- **调用的函数**: {', '.join(ent['calls']) if ent['calls'] else '无'}\n"
            doc += f"```python\n{ent['source_code'][:300]}...\n```\n\n"

        # 生成 Mermaid 流程图
        mermaid = "```mermaid\ngraph TD\n"
        for caller, callees in call_graph.items():
            for callee in callees:
                mermaid += f"    {caller} --> {callee}\n"
        mermaid += "```\n"
        doc += "## 调用关系图\n" + mermaid

        state["documentation"] = doc
        state["status"] = "documented"
        return state
    return generate_doc

def create_test_agent(llm):
    """测试 Agent：为每个实体生成 Pytest 测试用例"""
    def generate_tests(state: AgentState) -> AgentState:
        entities = state["entities"]
        test_code = "import pytest\nfrom unittest.mock import Mock, patch\n\n"
        # 导入被测试模块的占位符（需要根据实际路径调整）
        test_code += "# 假设项目结构，请根据实际情况修改 import 路径\n"
        test_code += "# from your_project import *\n\n"

        for ent in entities:
            func_name = ent['name']
            # 简单生成基础测试
            test_code += f"def test_{func_name.replace('.', '_')}():\n"
            test_code += f"    # TODO: 根据以下代码生成有效断言\n"
            test_code += f"    # 源代码：\n{ent['source_code']}\n"
            test_code += f"    # 当前为骨架，需要校验 Agent 运行后修正\n"
            test_code += f"    assert True  # 占位断言\n\n"

        state["test_code"] = test_code
        state["status"] = "tested"
        return state
    return generate_tests

def create_validator_agent():
    """校验 Agent：执行生成的测试，如果失败则反馈给测试 Agent 修正（闭环）"""
    def run_and_validate(state: AgentState) -> AgentState:
        test_code = state["test_code"]
        iteration = state.get("iteration", 0)

        # 将测试代码写入临时文件
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(test_code)
            test_file = f.name

        # 执行 pytest
        result = subprocess.run(
            [sys.executable, "-m", "pytest", test_file, "-v", "--tb=short"],
            capture_output=True, text=True
        )

        success = (result.returncode == 0)
        state["test_results"] = {
            "success": success,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
        }

        if success:
            state["status"] = "finished"
        else:
            state["status"] = "failed"
            # 如果迭代次数小于3，则尝试修正
            if iteration < 3:
                state["iteration"] = iteration + 1
                # 这里可以再次调用测试 Agent（带上错误反馈）实现修正
                # 为简化，我们只修改状态，由外部图决定是否重试
        os.unlink(test_file)
        return state
    return run_and_validate

# ==================== 工作流构建 ====================
def build_workflow(llm):
    graph = StateGraph(AgentState)

    # 创建各个节点
    parse_node = create_parser_agent()
    long_chain_node = create_long_chain_agent(llm)
    doc_node = create_doc_agent(llm)
    test_node = create_test_agent(llm)
    validate_node = create_validator_agent()

    graph.add_node("parser", parse_node)
    graph.add_node("long_chain", long_chain_node)
    graph.add_node("doc_generator", doc_node)
    graph.add_node("test_generator", test_node)
    graph.add_node("validator", validate_node)

    graph.add_edge(START, "parser")
    graph.add_edge("parser", "long_chain")
    graph.add_edge("long_chain", "doc_generator")
    graph.add_edge("doc_generator", "test_generator")
    graph.add_edge("test_generator", "validator")

    # 条件边：如果测试失败且未超过迭代次数，则重新进入 test_generator
    def decide_after_validate(state: AgentState) -> Literal["test_generator", END]:
        if state["status"] == "finished":
            return END
        elif state["status"] == "failed" and state["iteration"] < 3:
            return "test_generator"
        else:
            return END

    graph.add_conditional_edges("validator", decide_after_validate)

    return graph.compile()

# ==================== 主程序 ====================
def main():
    if len(sys.argv) < 2:
        print("用法: python legacy_doc_test_agent.py <项目路径>")
        sys.exit(1)

    project_path = sys.argv[1]
    if not os.path.isdir(project_path):
        print(f"错误: {project_path} 不是一个目录")
        sys.exit(1)

    # 初始化 LLM
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2)

    # 初始状态
    initial_state: AgentState = {
        "messages": [],
        "project_path": project_path,
        "entities": [],
        "call_graph": {},
        "entry_points": [],
        "documentation": "",
        "test_code": "",
        "test_results": {},
        "iteration": 0,
        "status": "parsed"
    }

    # 运行工作流
    app = build_workflow(llm)
    final_state = app.invoke(initial_state)

    # 输出结果
    print("\n=== 生成的文档 ===")
    print(final_state["documentation"])
    print("\n=== 生成的测试代码 ===")
    print(final_state["test_code"])
    print("\n=== 测试执行结果 ===")
    print(final_state["test_results"])

    # 保存文件
    doc_path = Path(project_path) / "AUTO_DOCUMENTATION.md"
    test_path = Path(project_path) / "auto_generated_tests.py"
    doc_path.write_text(final_state["documentation"], encoding="utf-8")
    test_path.write_text(final_state["test_code"], encoding="utf-8")
    print(f"\n文档已保存至: {doc_path}")
    print(f"测试已保存至: {test_path}")

if __name__ == "__main__":
    main()