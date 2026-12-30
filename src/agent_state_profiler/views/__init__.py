"""HTML views of a run and the data of the run website (web/).

  graph_view.py      state_graph_view.html: the Action-State graph (template graph_view.html)
  resource_view.py   resource_view.html: resource monitor (template resource_view.html), built from
    resource_series.py   resources.jsonl samples -> time series
    resource_panels.py   the charts, their capacities and shared-node marks
    resource_trace.py    actions, episodes and LLM calls from the trace
  site.py            web/public/site-data: every run's views and summary, optionally encrypted
"""
