# Guideline documents for RPE grounding

Put vetted public-health source documents here (`.pdf`, `.md` or `.txt`), for
example WHO fact sheets on physical activity, healthy diet and mental health,
or CDC sleep guidance. Use the original publications, not summaries.

They are indexed with LlamaIndex into ChromaDB together with the curated
entries in `app/services/knowledge_base.py`, and retrieved passages become the
only facts the assistant may cite.

After adding or changing files, rebuild the index as a support/admin user
(`POST /api/support/knowledge-base/rebuild`) or restart the backend with an
empty `evotwin_guidelines` collection.

Check each document's licence; WHO fact sheets are CC BY-NC-SA 3.0 IGO.
This README is not indexed.
