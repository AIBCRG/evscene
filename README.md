# evscene

**Scenario-based synthetic event-camera datasets with ground-truth labels.** Work in progress.

Describe an application scenario (objects, motion, lighting, camera), get event-camera data
back with per-event instance and class labels, bounding boxes and object tracks.

Planned parts:

1. **Scenes**: scenario description, rendering and labelled dataset generation *(in progress)*
2. **Calibrate**: fit the sensor model to a real camera
3. **Bench**: benchmark tasks scored against ground truth
4. **Plan**: application planner for engineers
5. **Agent**: MCP interface for AI agents

## Install (development)

```bash
git clone https://github.com/AIBCRG/evscene.git
cd evscene
pip install -e ".[dev]"
pytest
```

MIT licence.
