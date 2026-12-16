/* 在 Node 里执行 index.html 中的真实 JS，配 DOM mock，验证完整识别链路。
   用法: node verify_pipeline.js
   这不是页面的一部分，只是开发期的验证脚本。 */
const fs = require('fs');
const vm = require('vm');

const html = fs.readFileSync(process.argv[2] || 'index.html', 'utf8');
const payload = html.match(/<script id="payload" type="application\/json">([\s\S]*?)<\/script>/)[1];
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const mainJS = scripts.find(s => s.includes('function predict(x)'));
if (!mainJS) throw new Error('找不到主脚本');

const ctx2d = {
  clearRect() {}, drawImage() {}, fillRect() {}, strokeRect() {}, fillText() {},
  stroke() {}, beginPath() {}, moveTo() {}, lineTo() {},
  createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
  putImageData() {}, getImageData: (x, y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
};
class El {
  constructor(id) {
    this.id = id; this.textContent = ''; this.innerHTML = ''; this.value = '';
    this.disabled = false; this.title = ''; this.width = 900; this.height = 200;
    this.style = {}; this.children = [];
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  addEventListener() {} append(...c) { this.children.push(...c); }
  appendChild(c) { this.children.push(c); }
  getContext() { return ctx2d; }
}
const els = new Map();
const getEl = id => { if (!els.has(id)) els.set(id, new El(id)); return els.get(id); };
getEl('payload').textContent = payload;
getEl('thmode').value = 'otsu';
getEl('thval').value = '128';
getEl('minw').value = '4';

const sandbox = {
  document: { getElementById: getEl, createElement: () => new El('created') },
  atob: s => Buffer.from(s, 'base64').toString('binary'),
  performance: { now: () => Date.now() },
  console, URL: { createObjectURL() {}, revokeObjectURL() {} },
  Image: class {}, ArrayBuffer, Float32Array, Uint8Array, Uint8ClampedArray,
  Math, JSON, Date, Number, String, Array, Object, Intl,
};
vm.createContext(sandbox);
vm.runInContext(mainJS, sandbox);

const gray = JSON.parse(fs.readFileSync('_sample_gray.json', 'utf8'));
sandbox.__GRAY = { w: gray.w, h: gray.h, gray: new Uint8Array(gray.gray), canvas: new El('src') };
vm.runInContext('SRC = __GRAY; run();', sandbox);

const out = getEl('outText').textContent;
const meta = getEl('outMeta').textContent;
console.log('识别结果 :', out);
console.log('运行信息 :', meta);
console.log('字符卡片 :', getEl('chips').children.length, '个');
console.log('分割框数 :', vm.runInContext('lastBoxes.length', sandbox));
console.log('');
if (out === 'HELLO2026') {
  console.log('>>> 完整链路通过：示例手写图片被正确识别为 HELLO2026');
  process.exit(0);
} else {
  console.log('>>> 未达到预期，需要检查预处理/分割');
  process.exit(1);
}
