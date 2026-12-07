# Condition-monitoring case study

The reference suite exposed 87 of 90 seeded alarm-workflow defects across 36 version pairs. 85 of those exposed defects changed an alarm timestamp or the alarm count. The remaining 2 exposed a measurement or normalization mismatch.

The first retained pressure-mapping example is monitoring-evaluation-may-01 (rulebb-1). This case belongs to the may incident cohort, and the particular test used the may/comparison replay segment beginning at 2020-05-23 01:10:54. The workflow expected TP3; the changed version read DV_pressure instead.

## Alarm timestamps

- Reference expected and healthy version: 2020-05-23 01:11:14, 2020-05-23 01:21:48, 2020-05-23 01:36:40, 2020-05-23 01:51:52, 2020-05-23 02:06:44, 2020-05-23 02:22:55, 2020-05-23 02:37:57, 2020-05-23 02:53:09.
- Changed version: 2020-05-23 01:11:14.

7 of 7 policies detected this seeded defect in the first ordinary run. This walkthrough describes the test and its oracle.

## Ordinary-run detections among defects that changed alarms

| Policy | Distinct defects detected per repetition |
|---|---:|
| focused_audit | 69 |
| focused_stage | 69 |
| greedy_artifacts | 77 |
| recent_failure | 70.5 |
| saner_scoring | 76.5 |
| selected_only | 72 |
| uniform_audit | 67 |
