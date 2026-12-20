# ArtificialCanineEngine (ACE)

A simulated golden retriever puppy whose personality is shaped by how it is raised.

Two puppies start from the same brain. One owner is patient and rewards calm behaviour; another is inconsistent. Over a simulated season they should grow into measurably different dogs. The brain behind that is built from parts that each come from real-dog data or real neuroscience, and every decision it makes can be inspected. Everything runs offline on a laptop, with a small embedded board (Jetson Orin Nano) as the later target. It can now see through a real stereo camera: it notices things, knows which way they are, reacts to them, and decides what it wants to do about them. The same eyes and brain also run as ROS 2 nodes.

This README walks through what is in the repository today, how the pieces fit, and where it is going.

---

## The brain, in one picture

```
        eyes: stereo camera ──► "what is it, which way, how far?"
                       │
              what the dog perceives
                       │
        ┌──────────────┼──────────────────┐
        ▼              ▼                  ▼
   Beliefs        Learning center      Emotions + needs
   "can this      "do I like this,     fear, play, seeking,
    hurt me?"      what pays off?"     frustration, panic, mood
        │              │                  │
        └──────► Scorer ◄─────────────────┘
                   ▲   "which option fits this moment best?"
                   │
              Personality
       (trainability, excitability, attachment,
        energy, boldness, impulsivity)
                   │
                   ▼
        Small local language model
     picks from the scorer's shortlist,
       writes a one-line dog "thought"
                   │
                   ▼
               behaviour
```

Each box is a separate module with its own tests. They are built and checked one at a time, before anything is wired around them.

---

## What is here today

| Part | File | What it does |
|---|---|---|
| Personality prior | `data/derived/personality_prior.json` | Means, spreads and correlations of six traits for golden retriever puppies, from Darwin's Ark (thousands of owner-surveyed dogs) |
| Emotion prior | `data/derived/emotion_prior.json` | Seven emotional tendencies for golden puppies, their correlation with the traits, and how fast each emotion fades |
| Behaviour targets | `data/derived/vidopet_targets.json` | How strongly each trait predicts filmed behaviour in a standard dog personality test (VIDOPET), with bootstrap intervals |
| Personality | `src/ace/core/personality.py` | Draws a puppy's starting traits from the prior |
| Beliefs | `src/ace/core/beliefs.py` | One belief per thing the dog has met: how likely it is to hurt, and how sure the dog is |
| Emotions | `src/ace/core/emotions.py` | Five fast emotions and a slow mood that jump at events and fade back to rest at each puppy's own pace |
| Needs | `src/ace/runtime/needs.py` | Battery, play, social and novelty needs that rise and fall with what the dog does, and pull on its mood |
| Scorer | `src/ace/core/scorer.py`, `scorer_tables.py`, `features.py` | Lists what the dog could do right now and scores how well each option fits the moment, with the terms behind every score |
| Selection | `src/ace/core/selection.py` | Decides when to stay with the current goal and when to switch: noisy evidence, a switching threshold, and boredom with whatever it has done for a while |
| Reviewer | `src/ace/core/reviewer.py`, `reviewer_prompt.py`, `src/ace/runtime/llm_client.py` | Hands the shortlist to a small local language model, which picks one option and writes the dog's one-line thought; falls back to the scorer if it is slow or wrong |
| Words for the reviewer | `src/ace/core/personality_text.py`, `src/ace/runtime/narrate.py` | Turns traits, the moment and each option into the plain sentences the language model reads |
| Measuring behaviour | `src/ace/eval/sequences.py` | Turns a run of the dog's choices into phases, timings and intensities, so behaviour can be tested |
| Shared types | `src/ace/contracts.py` | The small frozen dataclasses passed between modules |
| Eyes | `vision/src/ace_vision/` | Camera thread, a cheap motion check, an object detector, and the geometry that turns a box into a direction and a distance |
| Percept wire | `schema/percepts_v1.json`, `vision/src/ace_vision/wire.py` | What the eyes tell the brain: one versioned, validated JSON line per tick |
| Live loop | `src/ace/live/` | Reads what the eyes send, steps beliefs and emotions, scores and selects, and prints what the dog sees, feels, wants and thinks |
| ROS 2 interfaces | `ros/ace_msgs/` | The messages, one service and one action the nodes speak: percepts, wants, feelings, thoughts, status, look-at |
| ROS 2 nodes | `ros/ace_ros/` | A vision node and a brain node around the same code, a launch file, the gaze geometry, and exact replay of a recorded session |
| Eye simulator | `ros/ace_eye_sim/` | A C++ node that stands in for the eye servos: it turns the gaze at a limited speed when asked, and reports where the eyes point |

The raw datasets are not included, only summary statistics derived from them. See `NOTICE`.

---

## Walkthrough

### Setup

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

Python 3.12 or newer. The brain itself needs only numpy. The eyes are a separate package with extras for the camera and detector:

```bash
.venv/bin/pip install -e "vision[lab]"
.venv/bin/python -m pytest vision/tests
```

### 1. Every puppy is different

A puppy's six traits are drawn together from the golden retriever prior, so they correlate the way they do in real dogs. The same seed always gives the same puppy.

```python
from pathlib import Path
import numpy as np
from ace.core.personality import load_prior, sample_puppy

prior = load_prior(Path("data/derived/personality_prior.json"))
rng = np.random.default_rng(7)
print(sample_puppy(rng, prior))
```

```
# rounded
Traits(trainability=0.67, excitability=0.46, attachment=0.34, energy=0.40, boldness=0.71, impulsivity=0.60)
```

Traits are percentiles among all surveyed dogs (0 to 1). Later, upbringing moves them.

### 2. Learning what is dangerous

The dog keeps a belief about each thing it has met: two counts, bad things that happened near it (α) and quiet time spent with it (β). This is a Beta–Bernoulli belief:

- `harm = α / (α + β)`: how dangerous the thing seems.
- `unsure`: how spread out the belief still is, from 1 (no idea) towards 0 (very sure).

That one small model gives several real dog behaviours:

- **Fear:** a scary event raises harm.
- **Habituation:** calm exposure lowers it, faster up close.
- **Spontaneous recovery:** sleep fades half of what was learned, so some fear comes back the next day.
- **Generalisation:** a new thing inherits part of what the dog learned about its category.

```python
from ace.core.beliefs import Beliefs

dog = Beliefs()
dog.meet("vacuum_1", "vacuum", familiarity=0.4)
dog.on_innate("vacuum_1", "vacuum", b=-0.8)            # it roars
for _ in range(40):                                    # 40 quiet visits, about 1 m away
    dog.observe("vacuum_1", "vacuum", close=0.8, dt_s=2.0)
dog.sleep()
dog.meet("vacuum_2", "vacuum", familiarity=0.4)        # a different vacuum
```

| Moment | harm |
|---|---|
| first sight of vacuum_1 | 0.28 |
| after it roars | 0.57 |
| after 40 calm visits | 0.24 |
| next morning | 0.25 |
| first sight of vacuum_2 | 0.26 |

The second vacuum starts slightly *less* feared than the first did, because overall the dog's time with vacuums was mostly calm. `unsure` feeds the decision to go and check something out: checking is worth most when the dog doesn't yet know.

### 3. Feelings that fade

The dog has five fast emotions (seeking, fear, frustration, panic, play) and a slow mood. Each one drifts back to a resting level with a half-life: about two minutes for the fast emotions, about fourteen for mood. Seven emotional tendencies per puppy, from survey data on real golden retrievers, set where each emotion rests, how hard events push it and how quickly it settles.

A fearful puppy isn't more startled than a bold one. It stays scared for longer. Two puppies hear the vacuum roar:

```python
import json
from dataclasses import replace
from pathlib import Path
from ace.contracts import EmotionalTendencies, Needs
from ace.core.emotions import EmotionCore

prior = json.loads(Path("data/derived/emotion_prior.json").read_text())
bands = tuple((b["up_to_level"], b["multiplier"]) for b in prior["speeds"]["calm_down_bands"])
calm = Needs(battery=1.0, play=0.0, social=0.0, novelty=0.0)    # nothing it needs

avg = EmotionalTendencies(*[0.5] * 7)                            # every tendency average
timid = EmotionCore(replace(avg, fear=0.9), bands)
bold = EmotionCore(replace(avg, fear=0.1), bands)
for pup in (timid, bold):
    pup.on_innate(-0.8)                                          # it roars
for minute in range(60):
    for pup in (timid, bold):
        pup.step(60.0, calm)                                     # a quiet minute
```

| Minutes after the roar | fear, timid | fear, bold | mood, timid | mood, bold |
|---|---|---|---|---|
| 0 | 0.82 | 0.66 | −0.16 | −0.16 |
| 1 | 0.67 | 0.37 | −0.17 | −0.16 |
| 5 | 0.36 | 0.06 | −0.18 | −0.14 |
| 10 | 0.24 | 0.03 | −0.17 | −0.12 |
| 60 | 0.19 | 0.02 | −0.08 | −0.03 |

Both jump by the same 0.64 above where they rest. The timid puppy's fear takes over twice as long to fade, and its mood stays low longer because the lingering fear keeps pulling it down. Fear is back near rest within ten minutes; mood takes about an hour.

Needs work differently. They rise and fall in straight lines, and unmet ones pull mood down. With the owner out of the house, an average puppy's social need fills up in about twelve minutes, and panic follows it:

| Minutes alone | social need | panic | mood |
|---|---|---|---|
| 5 | 0.60 | 0.28 | −0.06 |
| 15 | 1.00 | 0.51 | −0.28 |
| 60 | 1.00 | 0.56 | −0.65 |

Emotions feed each other (fear lowers mood, low mood raises fear), but the links are kept weak on purpose. Once around the fear–mood loop, a nudge comes back 6% as big, so one bad scare fades instead of spiralling into a permanently miserable puppy.

### 4. Testing behaviour without one right answer

There is no single correct way for a dog to react to a scare, but there are generally right and generally wrong ones. So behaviour is tested as **sequences**: a scared dog backs away (A), may check the thing out (C), returns to its toy (R), and eventually plays (P). `measure_run` labels each moment of a run with its phase and measures it, and the tests judge those measurements.

```python
from ace.eval.sequences import SCARE_AND_RECOVER, measure_run

timeline = ([(t, "retreat_from:vacuum_1") for t in (0, 2)]
          + [(t, "investigate:vacuum_1") for t in (4, 6)]
          + [(t, "play_with:ball_1") for t in range(8, 22, 2)])
m = measure_run(SCARE_AND_RECOVER, timeline,
                roles={"trigger": "vacuum_1", "toy": "ball_1"})
```

```
phases         A A C C R R R R R P P
first_reached  {'A': 0, 'C': 4, 'R': 8, 'P': 18}
in_order       True
time_in        {'A': 4, 'C': 4, 'R': 10, 'P': 4}
```

It also reports backsteps (falling back to an earlier phase), how many times the dog switched goals, and whether the intensity of play tracks the emotion driving it. Sequences are data, so a new situation is a new definition, not new code.

### 5. Eyes

ACE's eyes are an Arducam B0574: two 1920×1200 cameras side by side, like a pair of eyes. For now it uses the left one; depth from the pair comes next. Seeing runs in its own process, which sends the brain small facts about each thing, never pictures:

```
camera thread ──► newest frame ──► motion check (every frame, on a small gray copy)
                                         │  something moved, or 0.25 s passed
                                         ▼
                                 object detector (YOLOX-S, 80 everyday categories)
                                         │  boxes
                                         ▼
               per thing: what it is, which way, how far, how sure, how old
                                         │  one JSON line per tick, 10 times a second
                                         ▼
                      brain: beliefs and emotions step, and say what changed
```

Direction comes from the pinhole camera model: a box's center `u` pixels from the image center is at `atan((cx − u) / f)` radians, left positive. Distance comes from size: a 6.5 cm ball that looks 34 pixels wide is about `f × 0.065 / 34` metres away.

You can try the whole path without a camera. A ball rolls across the view, one metre away:

```python
import json
from pathlib import Path
from ace.contracts import EmotionalTendencies, Needs
from ace.core.beliefs import Beliefs
from ace.core.emotions import EmotionCore
from ace.live.loop import LiveLoop
from ace.live.wire_in import entities_from_wire
from ace_vision.percepts import Detection, entity_records
from ace_vision.wire import encode_tick, decode_tick

prior = json.loads(Path("data/derived/emotion_prior.json").read_text())
bands = tuple((b["up_to_level"], b["multiplier"]) for b in prior["speeds"]["calm_down_bands"])
pup = EmotionCore(EmotionalTendencies(*[0.5] * 7), bands)
loop = LiveLoop(pup, Beliefs(), Needs(battery=1.0, play=0.0, social=0.0, novelty=0.0))

for t, x in [(0.0, 300), (1.0, 640), (2.0, 980)]:          # the ball's center, in pixels
    ball = Detection((x - 17, 343, x + 17, 377), 0.9, "sports ball")
    recs = entity_records([ball], (1280, 720), 528.5, {"sports ball": 0.065},
                          t_capture_s=t, now_s=t + 0.08)
    line = encode_tick(seq=int(t) + 1, t_s=t + 0.08, entities=recs)   # what goes down the pipe
    for out in loop.step(entities_from_wire(decode_tick(line), "desk"), now_s=t):
        print(out)
```

```
see sports_ball_1 1.01 m 33° left
feel seeking 0.10→0.30
want investigate:sports_ball_1 0.62 (fallback)
see sports_ball_1 1.01 m 0° ahead
see sports_ball_1 1.01 m 33° right
```

The ball is new, so seeking jumps, and the dog decides to go and look at it (how it decides is step 6; `fallback` means no language model was asked). Something new and close also carries a little wariness at first, because the dog has no reason yet to think it's harmless; as it stays quiet, the belief settles and the wariness fades.

With the camera plugged in, run the two halves joined by a pipe. `--show` opens a window with a labelled box around everything it sees, and a short trail behind each one:

```bash
# from WSL; python.exe is a Windows Python with the vision package and opencv-python installed
python.exe -m ace_vision --show | .venv/bin/python -m ace.live
```

Measured on a laptop CPU (Intel i7-12700H, no GPU yet):

| | |
|---|---|
| Camera | 28 frames a second, both eyes at 2560×720 |
| Detector | 57 ms per frame (median), 640×640 input |
| Capture to the brain | 78 ms typical, 125 ms at the 95th percentile |

Capture currently uses the Windows camera API: under WSL2, the camera's USB3 video doesn't survive the USB/IP passthrough (frames arrive empty), so the eyes run on Windows Python and pipe into the brain in WSL. The detector's weights are downloaded, not included; the command is at the top of `vision/src/ace_vision/detector.py`.

### 6. Choosing what to do

At every moment the dog has a list of things it could do: for each thing in view, investigate it, back away from it or bark at it (and play with, chew or steal it if it is a toy), plus goals with no target such as explore, rest or zoomies. The scorer gives each option a score for how well it fits the moment.

Each goal has a profile: a few conditions on emotions, needs, beliefs and what is nearby. "Retreat" wants fear high, the thing believed harmful, and the thing close. The conditions are soft (a little short of the mark scores a little less) and are combined so that one badly failed condition sinks the whole option. Personality moves where the conditions sit: a bold puppy needs more fear before backing away.

A ball and a vacuum are in the room. Then the vacuum roars:

```python
from dataclasses import replace
from ace.contracts import Emotions, EntityPercept, Moment, Needs, ThingBelief, Traits
from ace.core.scorer import Scorer, candidates

ball = EntityPercept("ball_1", "sports ball", (), "desk", distance_m=1.0, bearing_rad=0.0,
                     approach_mps=0.0, size_m=0.065, salience=1.0, confidence=0.9, familiarity=0.8)
vacuum = EntityPercept("vacuum_1", "vacuum", (), "desk", distance_m=1.5, bearing_rad=0.5,
                       approach_mps=0.0, size_m=0.3, salience=1.0, confidence=0.9, familiarity=0.2)

def moment(fear, harm):
    return Moment(
        emotions=Emotions(seeking=0.5, fear=fear, frustration=0.1, panic=0.1, play=0.4, mood=0.1),
        needs=Needs(battery=1.0, play=0.6, social=0.3, novelty=0.4),
        things=(ball, vacuum), owner=None,
        beliefs={"ball_1": ThingBelief(0.1, 0.2, 1.0, 9.0), "vacuum_1": ThingBelief(harm, 0.5, 1.0, 1.0)},
        feelings={"sports ball": 0.7}, q={})

avg = Traits(*[0.5] * 6)
roar = moment(fear=0.7, harm=0.6)
best = Scorer().rank(candidates(roar), roar, avg)[0]
print(best.candidate.option_id, round(best.score, 2), best.terms)
```

```
# rounded
retreat_from:vacuum_1 0.8 {'base': -0.11, 'emo': -0.07, 'need': 0.0, 'context': -0.0, 'belief': -0.05, 'learned': 0.0, 'sat': 0.0}
```

The terms are the explanation. They are logs that add up to the log of the score, so each one says how much that part of the moment held the option back (0 is "not at all"). The same call for four situations, with 16 options each:

| | Best option | Runner-up |
|---|---|---|
| quiet vacuum, average puppy | investigate the vacuum, 0.77 | chew the ball, 0.71 |
| vacuum roars, average puppy | retreat, 0.80 | investigate the vacuum, 0.37 |
| vacuum roars, bold puppy (boldness 0.95) | retreat, 0.63 | investigate the vacuum, 0.58 |
| vacuum roars, timid puppy (boldness 0.1) | retreat, 0.84 | wait by the door, 0.28 |

Everyone backs away from the roar. For the bold puppy it is a close call and it is nearly ready to go and look again; for the timid one nothing else comes close.

The best score does not win outright, or the dog would flip between goals whenever two scores crossed. Selection keeps a running tally per option that follows its score with a little noise. The dog switches only when a rival's tally leads the current goal's by a margin. An impulsive puppy has a smaller margin and more noise, so it changes its mind more easily, and so does any puppy when it is worked up. Whatever it has been doing for a couple of minutes slowly loses its appeal, and recovers once it stops.

When a switch is due, the rival, the current goal and up to two close contenders go to a small language model running locally. It is told who the puppy is and what is going on, replies with the number of one option and a one-line thought, and can only pick from that list. If it takes longer than 1.5 seconds or answers with anything else, the scorer's choice stands. The live loop prints the result as two lines of this form:

```
want play_with:sports_ball_1 0.36 (llm)
think <the dog's one-line thought>
```

The brain looks for a llama.cpp server on `127.0.0.1:8090`. `python -m ace.live --no-llm` runs without one, and every choice is then marked `(fallback)`.

### 7. The same thing, as ROS 2 nodes

The pipe in step 5 joins two programs. ROS 2 does the same job for many: each part becomes a node, and nodes talk over named topics. The eyes and the brain are wrapped as nodes without changing them, and the brain's own code never imports ROS.

```
 vision node ──► /percepts ──► brain node ──► /want  /feeling  /thought
      │                             └── /brain/status: what it wants and feels, on request
      └──► /percept_markers ──► rviz: an arrow from the eye to each thing it sees

 eye simulator ◄── /look_at: "turn the eyes to here"
      └──► where the eyes point now (a tf frame, head → eye_gaze → left_eye)
```

With ROS 2 Jazzy installed (Ubuntu 24.04):

```bash
source ros/env.sh
(cd ros && colcon build) && source ros/env.sh
ros2 launch ace_ros ace.launch.py rviz:=true no_llm:=true     # allow about 20 s for the first tick
```

rviz opens on a saved layout: the head, the eye, and an orange arrow to everything in view, as long as its distance (one metre when the distance is unknown). The eye simulator stands in for the eye servos until the head is built. It turns at up to 300° a second, refuses targets outside what the eye can reach, stops when a request is cancelled, and drops an old request when a new one arrives:

```bash
ros2 action send_goal /look_at ace_msgs/action/LookAt "{bearing_rad: 0.4, elevation_rad: 0.1}"
ros2 service call /brain/status ace_msgs/srv/GetStatus
```

Two delivery rules are chosen on purpose. `/percepts` is best effort and keeps only the newest message: a dog should act on what it sees now, not work through a backlog. What the brain says (`/want`, `/feeling`, `/thought`) is delivered reliably.

That first rule means a recording played back over the topic is not an exact rerun, so replay reads the recording directly:

```bash
ros2 bag record -s mcap -o ball_run /percepts /want /thought /feeling
ros2 run ace_ros replay ball_run
```

```
734 messages, 1230 lines through the node, 1230 lines direct
match
```

`match` means the ROS brain node and the plain Python loop produced the same lines from the same 73 seconds of camera data. Played over the topic instead, the same recording lost 3 of 1194 sightings on the way, and that was enough to change 12 of the 28 decisions.

| | |
|---|---|
| Vision node to brain node | 1 ms typical |
| Ticks | 10 a second |

```bash
python3 -m pytest ros/ace_ros/test
```

---

## Design choices

- **Grounded in real dogs.** Starting personalities and emotions come from large owner surveys of real golden retrievers. Behaviour targets come from filmed personality tests. Numbers that are still guesses are labelled as guesses.
- **Explainable.** Every choice comes with the terms that produced it. No module is a black box that "just learned it".
- **Decide first, then learn.** The decision-making core is built and tested on hand-made moments before the learning center, and both before the simulated world.
- **Deterministic.** Every random draw takes a generator passed in, so any run replays exactly from its seed.
- **Small and offline.** No cloud services. The language model is small enough to run locally, and only ever picks from options the scorer offers.
- **Eyes send facts, not pictures.** The vision process turns each frame into a few small records and moves on. Frames are not stored, and the brain never sees pixels.
- **The brain doesn't know about ROS.** The nodes are thin wrappers. The same loop runs from a pipe, from a topic or from a recording, and gives the same answer.

---

## Roadmap

| Step | | Status |
|---|---|---|
| 1 | Personality prior from Darwin's Ark | done |
| 2 | Behaviour targets from VIDOPET | done |
| 3 | Emotion prior from Darwin's Ark and C-BARQ | done |
| 4 | Decision core: emotions, beliefs, fit scorer, selection, language-model reviewer | first version working |
| 5 | Eyes: a real camera, object detection, and which way and how far each thing is | first version working |
| 6 | ROS 2: eyes and brain as nodes, a simulated eye, exact replay of a recording | first version working |
| 7 | Learning center modelled on the fruit fly mushroom body, compared against simpler learners on a test bench, including a spiking version | next |
| 8 | Eyes, continued: depth from both cameras, keeping track of things over time, knowing its owner, running on the Jetson | |
| 9 | Smallest world loop: a room, perception, skills, one scripted owner, exact replay | |
| 10 | Brain cam: a live view of every decision | |
| 11 | Personality drift with upbringing | |
| 12 | Memory and sleep consolidation | |
| 13 | Hearing: learning words from the owner's voice | |
| 14 | Scripted owners and the main experiment: same puppy, different upbringing, different dog | |

---

## Data and credits

ACE uses summary statistics derived from Darwin's Ark (Morrill et al. 2022, CC0), the VIDOPET database (Turcsán et al. 2018, CC BY 4.0) and C-BARQ survey data (Ghirlanda et al. 2013, CC BY 4.0). Full citations and the changes made are in [`NOTICE`](NOTICE).

The eyes use the YOLOX object detector (Megvii, Apache-2.0): its code and pretrained weights are fetched from the official release at setup and are not included here. The nodes are built on ROS 2 Jazzy (Open Robotics, Apache-2.0), which is installed separately.
