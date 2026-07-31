# backend/memory/__init__.py
#
# Deliberately left without re-exports. Section 6.3 surfaced a circular
# import: this package's history.py pulls in backend.llm.response, while
# backend.llm.pipeline pulls ConversationHistory back in from this package.
# Eagerly re-exporting symbols here forces both packages to fully resolve
# before either can finish initialising, which loops.
#
# Callers should import directly from the submodule that defines what they
# need, e.g.:
#   from backend.memory.history import ConversationHistory
#   from backend.memory.documents import DocumentRegistry
#   from backend.memory.models import ConversationTurn, DocumentRecord
#   from backend.memory.db import init_db, get_session
# This matches how the rest of the codebase already imports from this
# package (see backend/llm/pipeline.py), so no other call sites change.
