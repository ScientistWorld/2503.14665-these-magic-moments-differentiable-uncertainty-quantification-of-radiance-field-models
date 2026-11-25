# Problem Definition

## Research Question

Radiance-field models (volumetric NeRF-style fields and 3D Gaussian splatting) render novel colour, depth and semantic-feature images of a scene they were trained on. Those renders are wrong in places: where the training views left geometry ambiguous, where surfaces were seen from few directions, at object boundaries, and where floaters or semi-transparent blobs sit in front of the scene. The question is how to tell, **from a trained model alone and before any ground truth for the new view is available**, which rendered pixels are likely to be wrong, and which candidate camera view would be most worth acquiring next.

## Setting in this benchmark

- Scenes are object-centric: 5-8 textured primitives (ellipsoids, boxes, cylinders) floating in front of a white background, each primitive with a semantic class. Ground truth colour, z-depth and 8-D semantic features are rendered analytically. Semantic labels carry smooth view-dependent noise, as features from a 2D vision-language segmenter would.
- For each scene two models are trained from 10 sparse views (64x64 pixels): a dense voxel grid rendered by ray marching, and a set of 3D Gaussians rendered by depth-sorted alpha compositing (the Gaussian model also carries semantic features). Both models composite a constant background (white colour, the far plane as depth, a zero semantic vector) behind the scene.
- A method receives a trained model, its render settings, the training camera poses and the camera poses of the views it must assess. It never sees images: no training images and no ground truth.
- For next-best-view (NBV) scenes, a Gaussian model trained from 4 clustered views is given together with 8 candidate camera poses; the method must say which candidate to acquire.

## Why It Matters

Uncertainty that tracks the actual rendering error tells a robot or a reconstruction pipeline where a radiance field cannot be trusted and where to look next. Methods that need extra training, ensembles or slow post-processing are hard to use in the loop; the benchmark asks for per-pixel uncertainty computed from the model that is already there.

## Success Criteria

A successful solution:

- produces, for every query view, per-pixel uncertainty images for colour and depth (and semantic features for Gaussian models) whose values are high where the model's own render is wrong and low where it is right;
- does so for both model families from the model parameters and camera poses alone;
- ranks NBV candidates so that adding the chosen view and continuing training yields a better model on held-out views than an uninformed choice;
- never uses ground truth of the views it is scored on.
