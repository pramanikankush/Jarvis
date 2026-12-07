# Jarvis workspace design

## Scope

This guide covers the chat workspace. The [Claude reference study](claude/DESIGN.md) is retained as historical design material.

## Chat layout

- On desktop, the left rail holds New chat, search, recent chats, and account controls. The transcript, starters, and composer share one maximum measure. An active transcript scrolls independently above the composer.
- The chat header opens the name editor. A draft name is saved with the first message. Each history row has a visible actions button for renaming, pinning, exporting, and deleting the chat.
- The Tools button sits beside the message field. File actions lead with attaching to the next message, followed by saving to the library and managing documents. Projects, spreadsheets, memory, tasks, notes, and additional prompts use the same entry point. Active project and pending attachment chips appear above the composer.
- Below 768 px, a header button opens chat history. Tools remain beside the message field, and managers open as bottom sheets. The visible viewport governs workspace height when the mobile keyboard is open.

## Visual system

- Warm cream is the chat canvas, paper is the control and panel surface, and charcoal is the chat-history background. Terracotta marks sending, selection, and focus. State colors carry warnings and failures.
- Use Cormorant Garamond for display headings, Inter for controls and chat text, and JetBrains Mono for code. The [workspace stylesheet](static/style.css) holds the palette and type tokens.
- Use inline progress for indexing and short confirmations for completed actions. Controls have a visible keyboard focus state. Escape dismisses the current menu, panel, or mobile history drawer.
