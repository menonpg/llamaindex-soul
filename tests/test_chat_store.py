"""
Tests for llamaindex-soul chat store module.

Run with: python -m pytest tests/ -v
Or standalone: python tests/test_chat_store.py
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

# Add parent to path for standalone execution
sys.path.insert(0, str(Path(__file__).parent.parent))

from llamaindex_soul import SoulChatStore


class TestSoulChatStore:
    """Test suite for SoulChatStore."""
    
    def setup_method(self):
        """Create a temp directory for each test."""
        self.test_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Clean up temp directory."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    def test_init_creates_directory(self):
        """Test that initialization creates storage directory."""
        storage_dir = os.path.join(self.test_dir, "chat_store")
        store = SoulChatStore(storage_dir=storage_dir, use_hybrid=False)
        
        assert os.path.exists(storage_dir)
    
    def test_get_messages_empty(self):
        """Test getting messages for non-existent key."""
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        messages = store.get_messages("user1")
        assert messages == []
    
    def test_add_message(self):
        """Test adding a message."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="Hello!"))
        
        messages = store.get_messages("user1")
        assert len(messages) == 1
        assert messages[0].content == "Hello!"
        assert messages[0].role == MessageRole.USER
    
    def test_add_multiple_messages(self):
        """Test adding multiple messages."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="Hi"))
        store.add_message("user1", ChatMessage(role=MessageRole.ASSISTANT, content="Hello!"))
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="How are you?"))
        
        messages = store.get_messages("user1")
        assert len(messages) == 3
    
    def test_set_messages(self):
        """Test setting messages (overwrite)."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        # Add some messages first
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="Old message"))
        
        # Overwrite with new messages
        new_messages = [
            ChatMessage(role=MessageRole.USER, content="New message 1"),
            ChatMessage(role=MessageRole.ASSISTANT, content="New message 2"),
        ]
        store.set_messages("user1", new_messages)
        
        messages = store.get_messages("user1")
        assert len(messages) == 2
        assert messages[0].content == "New message 1"
    
    def test_delete_messages(self):
        """Test deleting all messages for a key."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="Test"))
        
        deleted = store.delete_messages("user1")
        assert len(deleted) == 1
        
        messages = store.get_messages("user1")
        assert messages == []
    
    def test_delete_last_message(self):
        """Test deleting the last message."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="First"))
        store.add_message("user1", ChatMessage(role=MessageRole.ASSISTANT, content="Second"))
        
        deleted = store.delete_last_message("user1")
        assert deleted.content == "Second"
        
        messages = store.get_messages("user1")
        assert len(messages) == 1
        assert messages[0].content == "First"
    
    def test_delete_message_by_index(self):
        """Test deleting a message by index."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="First"))
        store.add_message("user1", ChatMessage(role=MessageRole.ASSISTANT, content="Second"))
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="Third"))
        
        deleted = store.delete_message("user1", 1)
        assert deleted.content == "Second"
        
        messages = store.get_messages("user1")
        assert len(messages) == 2
        assert messages[0].content == "First"
        assert messages[1].content == "Third"
    
    def test_get_keys(self):
        """Test getting all keys."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="Hi"))
        store.add_message("user2", ChatMessage(role=MessageRole.USER, content="Hello"))
        store.add_message("session_abc", ChatMessage(role=MessageRole.USER, content="Hey"))
        
        keys = store.get_keys()
        assert len(keys) == 3
        assert "user1" in keys
        assert "user2" in keys
        assert "session_abc" in keys
    
    def test_persistence_to_file(self):
        """Test that messages are persisted to markdown files."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="Hello world!"))
        store.add_message("user1", ChatMessage(role=MessageRole.ASSISTANT, content="Hi there!"))
        
        # Check file exists and has content
        file_path = Path(self.test_dir) / "user1.md"
        assert file_path.exists()
        
        content = file_path.read_text(encoding="utf-8")
        assert "Hello world!" in content
        assert "Hi there!" in content
        assert "User:" in content
        assert "Assistant:" in content
    
    def test_persistence_across_instances(self):
        """Test that messages persist across store instances."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store1 = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        store1.add_message("user1", ChatMessage(role=MessageRole.USER, content="Remember me"))
        store1.add_message("user1", ChatMessage(role=MessageRole.ASSISTANT, content="I will!"))
        
        # Create new instance with same directory
        store2 = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        messages = store2.get_messages("user1")
        assert len(messages) == 2
        assert messages[0].content == "Remember me"
    
    def test_recall_keyword_matching(self):
        """Test semantic search with keyword fallback."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="What database should we use?"))
        store.add_message("user1", ChatMessage(role=MessageRole.ASSISTANT, content="I recommend PostgreSQL."))
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="What about frontend?"))
        store.add_message("user1", ChatMessage(role=MessageRole.ASSISTANT, content="React is great."))
        
        results = store.recall("user1", "database")
        
        assert len(results) >= 1
        assert "PostgreSQL" in results[0]["content"] or "database" in results[0]["content"]
    
    def test_unicode_content(self):
        """Test handling unicode content."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        store.add_message("user1", ChatMessage(role=MessageRole.USER, content="こんにちは 🌸"))
        store.add_message("user1", ChatMessage(role=MessageRole.ASSISTANT, content="Hello! 你好"))
        
        messages = store.get_messages("user1")
        assert messages[0].content == "こんにちは 🌸"
        assert messages[1].content == "Hello! 你好"
        
        # Check file
        file_path = Path(self.test_dir) / "user1.md"
        content = file_path.read_text(encoding="utf-8")
        assert "こんにちは 🌸" in content
    
    def test_multiple_sessions(self):
        """Test handling multiple chat sessions."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        # Add messages to different sessions
        store.add_message("alice", ChatMessage(role=MessageRole.USER, content="Alice's message"))
        store.add_message("bob", ChatMessage(role=MessageRole.USER, content="Bob's message"))
        
        # Verify isolation
        alice_msgs = store.get_messages("alice")
        bob_msgs = store.get_messages("bob")
        
        assert len(alice_msgs) == 1
        assert len(bob_msgs) == 1
        assert alice_msgs[0].content == "Alice's message"
        assert bob_msgs[0].content == "Bob's message"
    
    def test_from_persist_path(self):
        """Test creating store from persist path."""
        from llama_index.core.llms import ChatMessage, MessageRole
        
        # Create and populate a store
        store1 = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        store1.add_message("user1", ChatMessage(role=MessageRole.USER, content="Persisted"))
        
        # Load from persist path
        store2 = SoulChatStore.from_persist_path(self.test_dir)
        
        messages = store2.get_messages("user1")
        assert len(messages) == 1
    
    def test_empty_recall(self):
        """Test recall on empty chat history."""
        store = SoulChatStore(storage_dir=self.test_dir, use_hybrid=False)
        
        results = store.recall("user1", "anything")
        assert results == []


def run_tests():
    """Run all tests and print results."""
    import traceback
    
    test_class = TestSoulChatStore()
    test_methods = [m for m in dir(test_class) if m.startswith("test_")]
    
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("llamaindex-soul test suite")
    print("=" * 60)
    print()
    
    for method_name in test_methods:
        test_class.setup_method()
        try:
            getattr(test_class, method_name)()
            print(f"✅ {method_name}")
            passed += 1
        except Exception as e:
            print(f"❌ {method_name}")
            print(f"   Error: {e}")
            traceback.print_exc()
            failed += 1
        finally:
            test_class.teardown_method()
    
    print()
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
