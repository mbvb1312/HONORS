# STRIDE-R Research and Novelty Audit

## Scope

STRIDE-R is a training-free, fixed-camera method for inferring dominant
image-plane traffic directions and direction-conditioned road-use regions from
vehicle detections. Exact physical lane count and lane-boundary reconstruction
are secondary outputs. The method does not claim to replace calibrated
bird's-eye-view systems or supervised lane-segmentation networks.

The available evaluation set contains 47 manually annotated, ordinary traffic
videos at 960 x 540 resolution. It can support an in-domain evaluation of
direction and region inference. It cannot support claims about night, rain,
camera motion, unusual resolutions, or cross-dataset generalization.

## Mandatory Corrections to the Existing Draft

- The old mean IoU of 0.599 was computed in a way that did not penalize missed
  ground-truth lanes. Under one-to-one matching with missed lanes assigned
  zero, the currently stored 45-scene STRIDE mean is 0.5474. Final values must
  come from the completed rerun.
- The reported `p = 7.2 x 10^-4` cannot stand alone. The revised analysis
  reports the tested metric, paired sample size, normality check, bootstrap
  interval, paired t-test, Wilcoxon test, Cohen's dz, and rank-biserial effect.
- The LabelMe line endpoints are not reliable direction arrows: among 91 lanes
  with an official-track reference, 44 lines align A-to-B and 47 align B-to-A.
  They validate a flow axis only.
- Directed ground truth is now derived automatically from official UA-DETRAC
  vehicle IDs and bottom-centre trajectories. With a minimum of three track
  segments and circular resultant length of at least 0.80, 85 lanes have a
  high-confidence directed reference. No new manual annotation is required.
- `MVI_40192.json` contains four polygons but repeats two lane labels. The old
  dictionary loader silently retained only two; the corrected loader preserves
  all four and records the relabeling.
- Remove Cohen's kappa of 0.88 unless the second annotator's files and the
  exact calculation can be produced. No supporting artifact was found in the
  current workspace.
- Replace every "first" or "state-of-the-art" statement with a bounded,
  evidence-backed claim. The current literature already contains automatic
  fixed-camera lane-region and direction-learning systems.
- Remove claims about rain, night, camera shake, arbitrary viewpoints, graceful
  degradation, and real-time operation unless the final experiments directly
  measure them.

## Proposed Novel Component

### Cross-Flow Persistence Tensor (CFPT)

CFPT retains vehicle-motion evidence as a direction-by-space tensor over
independent, evidence-balanced temporal windows:

`E[w, k, y, x]`

where `w` is an evidence window, `k` is a circular direction bin, and `(x, y)`
is an image-grid location. Windows end after a target number of valid vehicle
displacements, rather than after a fixed duration. A low-traffic interval
therefore does not automatically become a false "no-lane" vote.

For every candidate region and direction, CFPT measures:

1. Directional purity: the fraction of local motion evidence assigned to the
   candidate flow.
2. Temporal persistence: the fraction of valid windows in which spatial
   support for the same circular direction reappears.
3. Persistence overlap: the mean fraction of the candidate region supported
   across those windows.

Candidates with weak repeated support are rejected. Differently directed
regions are allowed to overlap, so crossing traffic is not forced into one
mean direction or one mutually exclusive label map.

This component is implemented in `architectures/STRIDE_R.py`. Its value must be
established by the full ablation study; the name alone is not evidence of
novelty.

## Contribution Boundary

### Adapted or standard components

- YOLOv8 vehicle detection.
- Frame-to-frame nearest-neighbour box association inherited from STRIDE.
- Gaussian smoothing, morphology, connected components, and circular
  histograms.
- IoU-based region evaluation and standard statistical tests.
- General selective prediction or abstention concepts.

### New combination implemented for this study

- Vehicle ground-contact displacements accumulated as vehicle-width swept
  corridors in a circular direction field.
- Direction-first region formation that permits spatially overlapping traffic
  flows with different headings.
- Evidence-balanced windows that are defined by motion evidence rather than
  wall-clock duration.
- CFPT region-level persistence and direction-specific rejection.
- A reliability output that explicitly separates valid inference from
  insufficient or unstable evidence.

The paper should say "we propose this combination and test its components",
not "this is the first method" unless a systematic search establishes that
stronger claim.

## Specific Position Against Recent Work

Qiu et al.'s 2024 multiple-ROI lane-learning system is the closest recent
fixed-camera work found so far. Its public implementation:

- Creates road support from accumulated vehicle detections.
- Finds lane centres relative to horizontal ROI baselines.
- Groups vehicle points around those centres.
- Reports two lane directions: moving toward or away from the camera.
- Repeats lane learning in cycles and can adapt to PTZ changes.

STRIDE-R does not claim superiority to that complete system without a direct
experiment. Its narrower distinction is that direction is represented before
lane-region formation as arbitrary circular image-plane headings. This is
relevant for oblique approaches, turning movements, and crossing flows that
cannot be represented by a binary toward/away label. CFPT then asks whether
each direction-conditioned region recurs across independent evidence batches.

Modern ego-vehicle lane-segmentation networks solve a different input-output
task: they infer painted or geometric lane boundaries from a forward-facing
camera. They should be discussed, but their published metrics must not be
placed in the same quantitative table as fixed-camera, motion-derived traffic
directions unless both methods are evaluated under a genuinely common
annotation protocol.

## Ablation Study

Run all variants on the same 47 scenes, detections, matching rules, and ground
truth:

| Variant | Swept support | Purity filter | CFPT persistence |
| --- | ---: | ---: | ---: |
| STRIDE-R-Point | No | No | No |
| STRIDE-R-Swept | Yes | No | No |
| STRIDE-R-Purity | Yes | Yes | No |
| STRIDE-R-Full | Yes | Yes | Yes |
| STRIDE-CFPT | Original STRIDE regions | Original STRIDE | Reliability only |

`STRIDE-CFPT` is the conservative deployment variant: it preserves the
original STRIDE regions and direction estimates, then attaches CFPT
persistence and an abstention decision. This isolates whether the proposed
component can identify risky outputs without conflating that question with a
new region extractor.

Primary task:

- Undirected angular error for the current two-endpoint direction annotations.
- Direction coverage, with missed annotated directions counted explicitly.

Secondary task:

- Recall-aware mean region IoU.
- Region precision, recall, and F1 under one-to-one Hungarian matching.
- Absolute lane-count error, described as exploratory.

Reliability task:

- Coverage after abstention.
- Error among retained outputs.
- Fraction of catastrophic failures rejected.
- Association between confidence and observed error.

Report a paired bootstrap 95% confidence interval, paired t-test assumptions,
Wilcoxon signed-rank result, Cohen's dz, and rank-biserial effect size. No
single p-value should be presented without its tested metric, sample size,
assumptions, interval, and effect size.

## Scalability

- Video length: use frame count and processing time across all 47 scenes.
- Traffic density: use mean detections per processed frame and valid
  displacement count.
- Resolution sensitivity: downscale a frozen subset of the same videos and
  transform the existing annotations by the same scale factor. This tests
  numerical sensitivity without new manual annotation, but it is not evidence
  of new camera-domain generalization.

## Naming of Existing Baselines

Do not rename MAHA or ANGELA to make them appear to be external published
methods. If they are author-created variants, label them transparently as
internal baselines and define every component. Neutral labels such as
`Internal-Density` and `Internal-VMM` are acceptable only if the paper gives
the mapping to the old names. External comparisons must retain the original
published method names and citations.

## Tool Workflow

### Perplexity

Use it for rapid discovery of 2024-2026 papers, citation chaining, and locating
official DOI, publisher, arXiv, code, and dataset pages. Export candidate
references, then verify every bibliographic field and technical claim against
the primary paper. Do not cite a Perplexity answer.

Suggested query:

> Find fixed-surveillance-camera methods published from 2023 onward that
> automatically infer traffic-lane regions and travel directions from vehicle
> detections or trajectories. Separate them from ego-vehicle lane-marking
> segmentation. For each work, provide DOI, official paper URL, code URL,
> inputs, outputs, direction representation, datasets, and evaluation metrics.

### Paperguide

Use it after collecting the PDFs. Extract a structured table with columns for
camera type, supervision, calibration, detector/tracker, motion
representation, supported direction geometry, lane-region output, temporal
adaptation, dataset, metrics, limitations, and code availability. Its value is
cross-paper synthesis and traceability, not deciding novelty automatically.

### QED Science

Use it only after the experiments and revised draft are complete. Ask it to
separate supported contribution claims from adaptations, challenge the logic
linking each result to each conclusion, and identify missing evidence. Review
its upload and data-use terms before sending an unpublished manuscript.

## Claims to Avoid

- "First such annotation."
- "Works in all traffic conditions."
- "Real-time" without measured uncached runtime and hardware.
- "More accurate than deep learning" without a matched experiment.
- "Reliable" without risk-coverage evidence.
- "Scalable to resolution" from a single native resolution.
- "Lane detection" as the only headline when direction inference is the
  strongest and best-annotated task.
