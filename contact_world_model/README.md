# Contact World Model

Reusable code behind the final cells of `OpenVLA39_WorldModel.ipynb`.

- Inputs: paired right/left tactile RGB, paired right/left FOTS marker-flow images, and gripper
  opening over causal windows.
- Outputs: in-contact slip probability plus continuous translation/rotation magnitude, object-lost
  probability, in-hand 6-DoF pose, per-finger normal force, and grasp-onset probability (grasp
  pose = pose head at onset).
- Labels (manifest v2, `data.derive_targets`): gated on real GelSight contact, not on the
  controller's holding phase -- slip requires contact, pose is supervised only while holding and
  in contact, and "holding but nothing touching" is its own object-lost class.
- Backbones: a compact RGB+flow CNN baseline or Meta Sparsh DINO ViT-S/16 plus a flow branch.
- Splits: 804/50/50 train/validation/test by episode. DROPO replays stay with their seed demo in
  train; validation and test are real OpenVLA rollouts with no DROPO replay. No-slip episodes are kept.
- Evaluation: classification thresholds are selected on validation and applied once to test; each
  frame is scored once with >= 8 frames of causal history.
- Data inspection (`samples.py`, OpenVLA41 Cell 9, read-only): the slip rule stored in every
  `slip_ground_truth.npz`, and one synchronized video per demo -- scene camera, both pads' tactile
  RGB + marker flow, and a timeline of `slip_binary`, the slip tag, drift from the grasp pose,
  gripper opening, and pad forces.

The official Sparsh source is pinned at commit `fee6a05a97330eca014b59c71ac41596fe3974a7`
under `external/sparsh`. Its package initializers are narrowed to encoder-only imports so the existing
OpenVLA environment does not need Sparsh's unrelated Hydra/Lightning SSL-training stack. Sparsh code
and weights are CC-BY-NC-4.0 and therefore non-commercial.
