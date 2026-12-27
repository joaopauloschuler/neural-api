/*
 * tiny-depth-model.js -- puts the tiny depth model of tests/fixtures in the place of Depth Anything V2 Small, so that Blur
 * Background and Moving 3D Photo run without a download. Its depth has no meaning.
 * Run: node webui/tests/tiny-depth-model.js CACHE_DIR  (then start the server with NEURAL_API_HUB_CACHE=CACHE_DIR)
 */
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..', '..');
const FIXTURES = path.join(ROOT, 'tests', 'fixtures');
// csPicoDepthPreprocessor of the selftest.
const PREPROCESSOR = { do_normalize: true, do_pad: false, do_rescale: true, do_resize: true, ensure_multiple_of: 2,
  image_mean: [0.485, 0.456, 0.406], image_processor_type: 'DPTImageProcessor', image_std: [0.229, 0.224, 0.225],
  keep_aspect_ratio: true, resample: 3, rescale_factor: 0.00392156862745098, size: { height: 518, width: 518 } };

const catalogue = JSON.parse(fs.readFileSync(path.join(ROOT, 'webui', 'catalogue', 'blur', 'depth-anything-v2.json'), 'utf8'));
const source = catalogue.variants[0].sources[0];
const folder = path.join(process.argv[2], source.repo, source.revision);
fs.mkdirSync(folder, { recursive: true });
fs.copyFileSync(path.join(FIXTURES, 'tiny_depth_anything_v2.safetensors'), path.join(folder, 'model.safetensors'));
fs.copyFileSync(path.join(FIXTURES, 'tiny_depth_anything_v2_config.json'), path.join(folder, 'config.json'));
fs.writeFileSync(path.join(folder, 'preprocessor_config.json'), JSON.stringify(PREPROCESSOR));
console.log(folder);
