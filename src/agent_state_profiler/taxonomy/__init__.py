"""Taxonomy state of each state: Semantic / Episodic / Procedural / Execution / Persona.

segments.py splits a state's text into labeling units; offline_labeler.py labels a finished run;
runtime_labeler.py labels states while the run goes, for the adapter. Both use
configs/taxonomy/label_prompt.md, so their labels are comparable."""
