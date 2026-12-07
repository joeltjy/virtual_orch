Golden fixtures of the lead-sheet viewer port (app/source/leadsheet, test/source/LeadSheet*Test.cpp).

Made from the Python / JS prototype in the orchestration repo (leadsheet/), not by the app:
  cd orchestration/leadsheet
  python port_fixtures/export_golden.py   -> <name>.txt, <name>.view.json  (algorithm A, algo_a.run_notes)
  node port_fixtures/view_golden.js       -> <name>.view.txt, chunks.txt     (viewer/app.js in a node vm)
then copy the .txt files here.

Inputs: synthetic (I-IV-V7-I at 0.6 s beats, eighths and triplets), oplog_1125_run0 (app oplog
2026-11-25_16-04-39 run0, first 60 s), maestro_145 / maestro_150 (MAESTRO performances, first 45 s).
