// soundtrack.js — turns the director's event list into the finished stereo mix (synthesised on background threads by audio.js).
Film.soundtrack = { mix: null, stats: null,
  async render(onProgress = () => {}) { const events = Film.director.events(), workers = Math.max(1, Math.min(2, (navigator.hardwareConcurrency || 4) - 2));
    // background threads first, one thread if memory is short, and the page's own thread (it freezes for some seconds) if threads are not allowed at all
    const args = { events, duration: Film.director.duration, sampleRate: 48000 };
    for (const w of [workers, 1, 0]) try { const r = w ? await Film.audio.renderAsync(args, { workers: w, onProgress }) : Film.audio.render(args); this.stats = r.stats; this.mix = r; break; } catch (e) { console.warn('soundtrack failed with ' + w + ' worker(s):', e); } onProgress(1); return this.mix; } };
