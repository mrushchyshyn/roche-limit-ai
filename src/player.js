// player.js — loading, playback clock, adaptive resolution and controls.
{
'use strict';
const $ = i => document.getElementById(i), view = $('view'), RATIO = 12 / 5;
const ic = { play: '<svg viewBox="0 0 24 24"><path d="M7 4v16l13-8z"/></svg>', pause: '<svg viewBox="0 0 24 24"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>', snd: '<svg viewBox="0 0 24 24"><path d="M4 9v6h4l6 5V4L8 9zM17 8a6 6 0 0 1 0 8l1.4 1.4a8 8 0 0 0 0-10.8z"/></svg>', mute: '<svg viewBox="0 0 24 24"><path d="M4 9v6h4l6 5V4L8 9zM17 9l5 6M22 9l-5 6" stroke="currentColor" stroke-width="2"/></svg>', full: '<svg viewBox="0 0 24 24"><path d="M4 9V4h5v2H6v3zM15 4h5v5h-2V6h-3zM4 15h2v3h3v2H4zM18 15h2v5h-5v-2h3z"/></svg>' };
$('logo').innerHTML = Film.title.svg(6); $('pp').innerHTML = ic.play; $('mute').innerHTML = ic.snd; $('full').innerHTML = ic.full;
const KEY = 'roche-limit-resume', store = (v) => { try { v === undefined ? sessionStorage.removeItem(KEY) : sessionStorage.setItem(KEY, JSON.stringify(v)); } catch {} }, stored = () => { try { return JSON.parse(sessionStorage.getItem(KEY)); } catch { return null; } };
const message = (text, button) => { const e = $('err'); e.style.display = 'grid'; e.textContent = ''; const p = document.createElement('p'); p.textContent = text; e.append(p); if (button) { const b = document.createElement('button'); b.className = 'solid'; b.textContent = button; b.onclick = () => location.reload(); e.append(b); b.focus(); } };
const fail = e => { console.error(e); message((started ? 'The film had to stop. ' : 'The film could not start. ') + (e && e.message || e), 'Reload'); };
// the graphics context goes away when memory runs out or the driver resets: stop cleanly and offer to carry on at a lower resolution
view.addEventListener('webglcontextlost', e => { e.preventDefault(); lost = true; const t = started ? now() : 0; if (playing) pause(); scene = null; store({ t, w: Math.max(640, Math.round(W * .66)) }); message('The graphics card ran out of memory or was reset. Close other tabs or programs if you can, then reload. The film will carry on from here at a lower resolution.', 'Reload'); });
const POSTER = 25.9;   // still shown behind the start screen
let scene, dur = 1, playing = false, started = false, clock = 0, last = 0, ac = null, gain = null, src = null, buf = null, acT0 = 0, dirty = true, idle = 0, said = -1, W = 1280, lost = false, live = false, ended = false, cap = 1920;
const prog = (p, m) => { $('pct').style.width = (p * 100).toFixed(1) + '%'; if (m) $('msg').textContent = m; };
const now = () => playing ? (src ? clamp01(ac.currentTime - acT0, dur) : Math.min(dur, clock)) : clock, clamp01 = (x, m) => Math.max(0, Math.min(m, x));

/* sound: one finished stereo buffer, started at any offset; the audio clock drives the picture */
const startSound = at => { stopSound(); if (!buf) return; src = ac.createBufferSource(); src.buffer = buf; src.connect(gain); const when = ac.currentTime + .03; src.start(when, at); acT0 = when - at; };
const stopSound = () => { if (src) { try { src.stop(); } catch {} src.disconnect(); src = null; } };
const play = async () => { if (playing || lost) return; if (!ac) { ac = new AudioContext({ latencyHint: 'playback' }); gain = ac.createGain(); gain.connect(ac.destination); setVol(); }
  if (ac.state !== 'running') await ac.resume().catch(() => {}); if (!buf && Film.soundtrack.mix) { const m = Film.soundtrack.mix; buf = ac.createBuffer(2, m.L.length, m.sampleRate); buf.copyToChannel(m.L, 0); buf.copyToChannel(m.R, 1); Film.soundtrack.mix = null; }
  if (clock >= dur - .05) clock = 0; startSound(clock); playing = true; started = true; last = performance.now(); $('veil').classList.add('gone'); $('veil').inert = true; $('play').blur(); $('pp').innerHTML = ic.pause; $('pp').setAttribute('aria-label', 'Pause'); wake(); };
const pause = () => { clock = now(); playing = false; stopSound(); $('pp').innerHTML = ic.play; $('pp').setAttribute('aria-label', 'Play'); wake(); };
const seek = t => { clock = clamp01(t, dur); if (playing) startSound(clock); dirty = true; };
const setVol = () => { if (gain) gain.gain.value = $('mute').dataset.on ? 0 : (+$('vol').value) ** 1.6; };

/* resolution: fixed, or automatic from measured frame time */
const STEPS = [1920, 1680, 1440, 1280, 1120, 960, 800, 640]; let step = 0, slow = 0, fast = 0, avg = 16, settle = 0;
const maxW = () => Math.min(cap, Math.round(view.clientWidth * (devicePixelRatio || 1)));
const setRes = w => { w = Math.max(480, w & ~1); const h = Math.round(w / RATIO) & ~1; if (view.width === w && view.height === h) return; view.width = w; view.height = h; W = w; Film.renderer.resize(w, h); dirty = true; settle = 12; };
const fit = () => { const v = $('res').value; if (v !== 'auto') return setRes(+v); const m = maxW(); while (step < STEPS.length - 1 && STEPS[step] > m * 1.12) step++; setRes(Math.min(STEPS[step], Math.max(640, m))); };
const adapt = ms => { if (settle > 0) { settle--; return; } if ($('res').value !== 'auto' || !playing) return; avg += (ms - avg) * .08; slow = avg > 30 ? slow + 1 : 0; fast = avg < 18.5 ? fast + 1 : 0;
  if (slow > 14 && step < STEPS.length - 1) { step++; slow = 0; avg = 20; fit(); } else if (fast > 420 && step > 0 && STEPS[step - 1] <= maxW() * 1.12) { step--; fast = 0; fit(); } };

const loop = ts => { if (lost || !scene) return; requestAnimationFrame(loop); const ms = ts - last; last = ts; if (playing) { if (!src) clock += Math.min(.1, ms / 1000); else clock = now(); if (clock >= dur - .02) { pause(); clock = 0; started = false; ended = true; dirty = true; $('bar').classList.add('off'); setTimeout(() => { if (playing) return; $('play').textContent = 'Play again'; $('veil').inert = false; $('veil').classList.remove('gone'); $('play').focus({ preventScroll: true }); }, 1800); } adapt(ms); }
  const t = started ? clock : ended ? dur - .01 : POSTER; Film.overlay.off = !started; if (playing || dirty) { dirty = false; try { Film.renderer.frame(scene, t); } catch (e) { playing = false; stopSound(); scene = { build: () => ({}) }; fail(e); } }
  $('pos').value = clock / dur * 1000; const sec = Math.floor(clock); if (sec !== said) { said = sec; $('pos').setAttribute('aria-valuetext', `${sec / 60 | 0}:${String(sec % 60).padStart(2, '0')}`); } $('pos').style.setProperty('--p', clock / dur * 100 + '%'); $('time').textContent = `${clock / 60 | 0}:${String(clock % 60 | 0).padStart(2, '0')} / ${dur / 60 | 0}:${String(Math.round(dur % 60)).padStart(2, '0')}`;
  if (started && playing && ts - idle > 2200) { $('bar').classList.add('off'); document.body.style.cursor = 'none'; } };
const wake = () => { idle = performance.now(); if (started) $('bar').classList.remove('off'); document.body.style.cursor = ''; };
const toggle = () => { if (live) playing ? pause() : play(); };
const full = () => { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {}); };
$('play').onclick = play; $('pp').onclick = toggle; let woke = false; view.addEventListener('pointerdown', e => { woke = e.pointerType === 'touch' && playing && $('bar').classList.contains('off'); }, true); view.onclick = () => { if (woke) { woke = false; return; } toggle(); }; $('full').onclick = full; $('mute').onclick = () => { const m = $('mute'); m.dataset.on = m.dataset.on ? '' : '1'; m.innerHTML = m.dataset.on ? ic.mute : ic.snd; m.setAttribute('aria-label', m.dataset.on ? 'Unmute' : 'Mute'); setVol(); }; $('vol').oninput = setVol; $('res').onchange = () => { step = 0; fit(); }; $('pos').oninput = e => { seek(e.target.value / 1000 * dur); wake(); };
for (const e of ['mousemove', 'pointerdown', 'focusin']) addEventListener(e, wake); let rz = 0; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (!scene || !live) return; if (!playing) step = 0; fit(); }, 250); });
addEventListener('keydown', e => { if (e.target.tagName === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey || !live) return; const k = e.key; if (e.target.id === 'vol' && k.startsWith('Arrow')) return wake(); if (k === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); toggle(); } else if (k === 'ArrowRight' || k === 'ArrowLeft') { if (started) { e.preventDefault(); seek(now() + (k === 'ArrowRight' ? 5 : -5)); } } else if (k === 'f') full(); else if (k === 'm') $('mute').click(); wake(); });
document.addEventListener('visibilitychange', () => { if (document.hidden && playing) pause(); });

(async () => {
  const label = { sky: 'Placing the stars', planet: 'Growing continents and weather', destruct: 'Finding the fault lines', ships: 'Laying down hulls', fx: 'Mixing the ordnance', post: 'Grinding the lens' };
  const back = stored(); store(); if (back) cap = back.w;
  Film.quality = 1; Film.initGL(view); scene = Film.scenes.film; let g = 0, a = 0; const show = m => prog(g * .55 + a * .45, m);
  Film.renderer.init(); await new Promise(r => setTimeout(r, 30));
  // ships' dimensions drive the choreography, and the choreography drives the sound, so ships load first
  const order = ['ships', ...Film.MODULES.filter(m => m !== 'ships')]; const ready = Film.loadModules(order.slice(0, 1), () => show(label.ships)).then(() => { scene.init(); dur = scene.duration; });
  await ready; const sound = Film.soundtrack.render(p => { a = p; show(); }); await Film.loadModules(order.slice(1), (p, n) => { g = Math.max(g, p * .9); show(label[n] || 'Compiling shaders'); }); g = 1; fit();
  // draw one hidden frame of every kind of shot, so no shader or texture is used for the first time during playback
  view.style.visibility = 'hidden'; const WARM = [3, 15, 21, 26.5, 34.5, 38.2, 46.6, 48.8, 55, 61, 67.5, 73.1, 76.5, 82.5, 89.5, 95.1, 98.5, 110.5]; for (const [i, t] of WARM.entries()) { show('Rehearsing the shots'); g = 1; Film.overlay.off = true; Film.renderer.frame(scene, t); Film.gl.finish && Film.gl.finish(); prog(.55 + a * .45 - .06 * (1 - i / WARM.length)); await new Promise(r => setTimeout(r, 0)); } if (lost) return;
  Film.renderer.frame(scene, POSTER); view.style.visibility = '';
  show('Synthesising the soundtrack'); if (!await sound) { $('note').textContent = 'The sound could not be prepared on this computer, so the film will play silently. Closing other programs and reloading may help.'; } if (lost) return; live = true; show('Ready'); if (back && back.t > 1) { clock = Math.min(back.t, dur - 2); $('play').textContent = 'Carry on'; } idle = performance.now(); $('load').hidden = true; $('play').hidden = false; $('play').focus({ preventScroll: true }); window.__playerReady = true; requestAnimationFrame(loop);
})().catch(fail);
}
