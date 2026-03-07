"""
llamaindex-soul: Markdown-native chat storage for LlamaIndex.

Human-readable, git-versionable chat history powered by soul-agent.

Usage:
    from llamaindex_soul import SoulChatStore
    from llama_index.core.memory import ChatMemoryBuffer
    
    chat_store = SoulChatStore()
    memory = ChatMemoryBuffer.from_defaults(
        token_limit=3000,
        chat_store=chat_store,
        chat_store_key="user1",
    )

With an agent:
    from llama_index.core.agent import FunctionAgent
    
    agent = FunctionAgent(tools=tools, llm=llm)
    await agent.run("Hello!", memory=memory)

Semantic search:
    results = chat_store.recall("user1", "What did we discuss?")

Part of the soul ecosystem:
- soul-agent: Core RAG + RLM library
- crewai-soul: CrewAI integration
- langchain-soul: LangChain integration
- llamaindex-soul: LlamaIndex integration (this package)
"""

from .chat_store import SoulChatStore, SoulMemory

__version__ = "0.1.0"

__all__ = ["SoulChatStore", "SoulMemory"]
