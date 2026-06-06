# -*- coding: utf-8 -*-


class ConversationManager:
    def __init__(self, max_turns=5):
        self.messages = []
        self.max_turns = max_turns

    def add_message(self, role, content):
        self.messages.append({"role": role, "content": content})

    def get_history(self, max_turns=None):
        turns = max_turns or self.max_turns
        return self.messages[-turns * 2:]

    def clear(self):
        self.messages = []

    def get_context_string(self, max_turns=None):
        history = self.get_history(max_turns)
        if not history:
            return ""
        lines = ["\n对话历史："]
        for msg in history:
            role_label = "用户" if msg["role"] == "user" else "助手"
            content = msg["content"]
            if len(content) > 200:
                content = content[:200] + "..."
            lines.append(f"- {role_label}: {content}")
        return "\n".join(lines)