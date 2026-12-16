"""
SoulChatStore: Markdown-native chat storage for LlamaIndex.

Stores chat history in human-readable markdown files
that you can edit and version-control with git.

Uses soul-agent's RAG + RLM hybrid retrieval under the hood.
"""

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from llama_index.core.storage.chat_store.base import BaseChatStore
from llama_index.core.llms import ChatMessage, MessageRole
from pydantic import Field, PrivateAttr


# Try to import soul-agent for advanced features
_SOUL_AGENT_AVAILABLE = False
_HybridAgent = None

try:
    from hybrid_agent import HybridAgent as _HybridAgent
    _SOUL_AGENT_AVAILABLE = True
except ImportError:
    try:
        from soul import Agent as _HybridAgent
        _SOUL_AGENT_AVAILABLE = True
    except ImportError:
        pass


class SoulChatStore(BaseChatStore):
    """
    Chat store backed by markdown files.
    
    Stores chat history in MEMORY.md with timestamps, organized by session key.
    Uses soul-agent for RAG + RLM hybrid retrieval when available.
    
    Usage:
        from llamaindex_soul import SoulChatStore
        from llama_index.core.memory import ChatMemoryBuffer
        
        chat_store = SoulChatStore()
        memory = ChatMemoryBuffer.from_defaults(
            token_limit=3000,
            chat_store=chat_store,
            chat_store_key="user1",
        )
    """
    
    # Pydantic fields
    storage_dir: str = Field(default="./chat_memory")
    use_hybrid: bool = Field(default=True)
    provider: str = Field(default="anthropic")
    mode: str = Field(default="auto")
    
    # Private attributes
    _store: Dict[str, List[ChatMessage]] = PrivateAttr(default_factory=dict)
    _hybrid_agents: Dict[str, Any] = PrivateAttr(default_factory=dict)
    _storage_path: Path = PrivateAttr()
    
    def __init__(
        self,
        storage_dir: str = "./chat_memory",
        use_hybrid: bool = True,
        provider: str = "anthropic",
        mode: str = "auto",
        **kwargs
    ):
        """
        Initialize SoulChatStore.
        
        Args:
            storage_dir: Directory to store chat files
            use_hybrid: Enable soul-agent RAG+RLM retrieval
            provider: LLM provider for hybrid retrieval
            mode: soul-agent HybridAgent mode ("auto"|"rag"|"rlm"|"graph"|
                  "xmemory"|"xmemory-llm"|...). Pass "xmemory" to use the
                  v0.3.0 hierarchical decouple-then-aggregate retrieval.
        """
        super().__init__(storage_dir=storage_dir, use_hybrid=use_hybrid, provider=provider, mode=mode, **kwargs)
        
        self._storage_path = Path(storage_dir)
        self._storage_path.mkdir(parents=True, exist_ok=True)
        self._store = {}
        self._hybrid_agents = {}
        
        # Load existing messages
        self._load_all()
    
    def _get_file_path(self, key: str) -> Path:
        """Get the file path for a chat key."""
        # Sanitize key for filename
        safe_key = re.sub(r'[^\w\-]', '_', key)
        return self._storage_path / f"{safe_key}.md"
    
    def _load_all(self) -> None:
        """Load all existing chat files."""
        if not self._storage_path.exists():
            return
        
        for file_path in self._storage_path.glob("*.md"):
            if not file_path.name.endswith("_SOUL.md"):
                key = file_path.stem
                self._store[key] = self._load_messages(file_path)
    
    def _load_messages(self, file_path: Path) -> List[ChatMessage]:
        """Load messages from a markdown file."""
        if not file_path.exists():
            return []
        
        content = file_path.read_text(encoding="utf-8")
        messages = []
        
        # Parse message entries
        # Format: ## YYYY-MM-DD HH:MM:SS UTC\n**role:** content
        pattern = r'## (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC)\n\*\*(\w+):\*\* (.*?)(?=\n## |\Z)'
        matches = re.findall(pattern, content, re.DOTALL)
        
        for timestamp, role, msg_content in matches:
            role_enum = MessageRole.USER if role.lower() in ["user", "human"] else MessageRole.ASSISTANT
            messages.append(ChatMessage(
                role=role_enum,
                content=msg_content.strip(),
            ))
        
        return messages
    
    def _save_messages(self, key: str, messages: List[ChatMessage]) -> None:
        """Save messages to a markdown file."""
        file_path = self._get_file_path(key)
        
        lines = [f"# Chat History: {key}\n"]
        
        for msg in messages:
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            role_name = "User" if msg.role == MessageRole.USER else "Assistant"
            lines.append(f"\n## {timestamp}")
            lines.append(f"**{role_name}:** {msg.content}\n")
        
        file_path.write_text("\n".join(lines), encoding="utf-8")
    
    def _append_message(self, key: str, message: ChatMessage) -> None:
        """Append a single message to a markdown file."""
        file_path = self._get_file_path(key)
        
        # Create file if doesn't exist
        if not file_path.exists():
            file_path.write_text(f"# Chat History: {key}\n\n", encoding="utf-8")
        
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        role_name = "User" if message.role == MessageRole.USER else "Assistant"
        entry = f"\n## {timestamp}\n**{role_name}:** {message.content}\n"
        
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(entry)
    
    def set_messages(self, key: str, messages: List[ChatMessage]) -> None:
        """Set messages for a key (overwrites existing)."""
        self._store[key] = list(messages)
        self._save_messages(key, messages)
    
    def get_messages(self, key: str) -> List[ChatMessage]:
        """Get messages for a key."""
        if key not in self._store:
            file_path = self._get_file_path(key)
            if file_path.exists():
                self._store[key] = self._load_messages(file_path)
            else:
                self._store[key] = []
        return self._store.get(key, [])
    
    def add_message(self, key: str, message: ChatMessage) -> None:
        """Add a message to a key."""
        if key not in self._store:
            self._store[key] = self.get_messages(key)
        
        self._store[key].append(message)
        self._append_message(key, message)
        
        # Update hybrid agent if available
        if self.use_hybrid and _SOUL_AGENT_AVAILABLE:
            self._update_hybrid_agent(key, message)
    
    def _update_hybrid_agent(self, key: str, message: ChatMessage) -> None:
        """Update hybrid agent with new message."""
        try:
            if key not in self._hybrid_agents:
                soul_path = self._storage_path / f"{key}_SOUL.md"
                if not soul_path.exists():
                    soul_path.write_text(
                        "# Soul\n\nYou are a helpful AI assistant.\n",
                        encoding="utf-8"
                    )
                
                try:
                    self._hybrid_agents[key] = _HybridAgent(
                        soul_path=str(soul_path),
                        memory_path=str(self._get_file_path(key)),
                        provider=self.provider,
                        mode=self.mode,
                    )
                except TypeError:
                    self._hybrid_agents[key] = _HybridAgent(
                        soul_path=str(soul_path),
                        memory_path=str(self._get_file_path(key)),
                        provider=self.provider,
                    )
            
            agent = self._hybrid_agents[key]
            if hasattr(agent, 'remember'):
                role = "User" if message.role == MessageRole.USER else "Assistant"
                agent.remember(f"{role}: {message.content}")
        except Exception:
            pass
    
    def delete_messages(self, key: str) -> Optional[List[ChatMessage]]:
        """Delete all messages for a key."""
        messages = self._store.pop(key, None)
        file_path = self._get_file_path(key)
        if file_path.exists():
            file_path.unlink()
        return messages
    
    def delete_message(self, key: str, idx: int) -> Optional[ChatMessage]:
        """Delete a message at index."""
        if key not in self._store:
            return None
        
        messages = self._store[key]
        if 0 <= idx < len(messages):
            removed = messages.pop(idx)
            self._save_messages(key, messages)
            return removed
        return None
    
    def delete_last_message(self, key: str) -> Optional[ChatMessage]:
        """Delete the last message for a key."""
        if key not in self._store or not self._store[key]:
            return None
        
        removed = self._store[key].pop()
        self._save_messages(key, self._store[key])
        return removed
    
    def get_keys(self) -> List[str]:
        """Get all chat keys."""
        keys = set(self._store.keys())
        
        # Also check filesystem
        if self._storage_path.exists():
            for file_path in self._storage_path.glob("*.md"):
                if not file_path.name.endswith("_SOUL.md"):
                    keys.add(file_path.stem)
        
        return list(keys)
    
    def recall(self, key: str, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Semantic search over chat history.
        
        Args:
            key: Chat session key
            query: Search query
            limit: Maximum results to return
            
        Returns:
            List of relevant messages with scores
        """
        if key in self._hybrid_agents:
            try:
                agent = self._hybrid_agents[key]
                result = agent.ask(query, remember=False)
                context = result.get("rag_context", "")
                if context:
                    return [{"content": context, "score": 1.0}]
            except Exception:
                pass
        
        # Fallback: keyword matching
        messages = self.get_messages(key)
        query_words = set(query.lower().split())
        scored = []
        
        for msg in messages:
            text = msg.content.lower()
            text_words = set(text.split())
            overlap = len(query_words & text_words)
            
            if overlap > 0:
                score = overlap / len(query_words)
                role = "User" if msg.role == MessageRole.USER else "Assistant"
                scored.append({
                    "content": f"{role}: {msg.content}",
                    "score": score,
                })
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:limit]
    
    def persist(self, persist_path: Optional[str] = None) -> None:
        """Persist all chat data to disk."""
        # Already persisted on each write, but force re-save all
        for key, messages in self._store.items():
            self._save_messages(key, messages)
    
    @classmethod
    def from_persist_path(cls, persist_path: str) -> "SoulChatStore":
        """Load chat store from a directory."""
        return cls(storage_dir=persist_path)


# Convenience alias
SoulMemory = SoulChatStore


__all__ = ["SoulChatStore", "SoulMemory"]
