# PRe-TactileVLA

**Predictive and Reflexive Tactile Grounding for VLA Robot Control**

A vision-language-action (VLA) policy sees the scene through a camera, but it cannot feel whether an
object is slipping between the fingers. This project adds a sense of touch to a pretrained VLA
policy, so that the robot can notice slip and keep a stable grasp.

> **Research question:** How can tactile feedback be integrated with a pretrained VLA policy to
> detect slip and support stable grasp execution when contact conditions change?

This is my MSc thesis project at Politecnico di Milano, developed at the UCL Robotics Lab. It was
previously called *Force-OpenVLA*. The work is ongoing, and the results will be added after
publication.

## Idea

Two loops run at different speeds. The large, slow model decides what to do. A small, fast tactile
loop looks after the grip.

```mermaid
flowchart LR
    A[Camera, instruction,<br/>robot state] --> B[VLA policy]
    B --> C[Motion controller]
    C --> D[Robot]
    D --> E[Tactile sensors<br/>on the fingers]
    E --> F[Slip detection]
    F --> G[Grip control]
    G --> D
```

The policy is OpenVLA-OFT, fine-tuned on pick-and-place demonstrations with a Franka Panda in MuJoCo.
The tactile sensors are simulated GelSight sensors.

## Repository

| Folder or file | Content |
| --- | --- |
| `OpenVLA*.ipynb` | main notebooks, in order of development |
| `contact_world_model/` | shared tactile code and tests |
| `slip_cnn/`, `tactile_sensor/` | slip detection and tactile sensor simulation |
| `finetuning/`, `openvla_helpers/` | dataset building, fine-tuning and helper scripts |
| `simulation_basics/`, `openvla_old_versions/` | first experiments and earlier notebooks |
| `external/patches/` | our changes to other people's code |

Datasets, model weights and the newest experiments are not included.

## Setup

Linux with an NVIDIA GPU is required.

```bash
git clone https://github.com/Fariborz-Eshraghi/force-vla.git
cd force-vla
conda env create -f environment.yml
conda activate openvla
```

Then rebuild the external code as described in
[`external/patches/README.md`](external/patches/README.md).

## People

**Fariborz Eshraghi**, supervised by Prof. Loris Roveda, Dr. Kiyanoush Nazari and
Prof. Thomas George Thuruthel.

## License

No open-source license has been added yet. Please ask before reusing the code. This is a research
prototype and has not been validated for use on a physical robot.
