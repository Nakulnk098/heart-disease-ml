/* ============================================================
   CardioScan AI — Frontend Logic
   ============================================================ */

document.addEventListener('DOMContentLoaded', () => {
    initParticles();
    initPredictionForm();
    initGraphFilters();
    initLightbox();
});

/* ── Background Particles ──────────────────────────────────── */
function initParticles() {
    const container = document.getElementById('bg-particles');
    if (!container) return;
    const colors = ['#4f7cff', '#8b5cf6', '#22d3ee', '#f43f5e'];
    for (let i = 0; i < 30; i++) {
        const p = document.createElement('div');
        p.className = 'particle';
        const size = Math.random() * 4 + 2;
        p.style.width = size + 'px';
        p.style.height = size + 'px';
        p.style.left = Math.random() * 100 + '%';
        p.style.background = colors[Math.floor(Math.random() * colors.length)];
        p.style.animationDuration = (Math.random() * 15 + 10) + 's';
        p.style.animationDelay = (Math.random() * 10) + 's';
        container.appendChild(p);
    }
}

/* ── Prediction Form ───────────────────────────────────────── */
function initPredictionForm() {
    const form = document.getElementById('prediction-form');
    const btn = document.getElementById('submit-btn');
    const resultSection = document.getElementById('result-section');
    const resetBtn = document.getElementById('reset-btn');

    if (!form) return;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        btn.classList.add('loading');
        btn.disabled = true;

        const formData = new FormData(form);

        try {
            const res = await fetch('/predict', { method: 'POST', body: formData });
            const data = await res.json();

            if (data.error) {
                alert('Error: ' + data.error);
                return;
            }

            renderResult(data);
            resultSection.classList.remove('hidden');
            resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        } catch (err) {
            alert('Request failed. Please try again.');
            console.error(err);
        } finally {
            btn.classList.remove('loading');
            btn.disabled = false;
        }
    });

    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            resultSection.classList.add('hidden');
            form.reset();
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
    }
}

/* ── Render Prediction Result ──────────────────────────────── */
function renderResult(data) {
    const isSafe = data.prediction === 0;
    const cls = isSafe ? 'safe' : 'danger';

    // Header
    const iconWrap = document.getElementById('result-icon-wrap');
    iconWrap.className = 'result-icon-wrap ' + cls;
    document.getElementById('result-icon').textContent = isSafe ? '💚' : '❤️‍🔥';

    const riskEl = document.getElementById('result-risk');
    riskEl.textContent = data.risk_level;
    riskEl.className = 'result-risk ' + cls;

    document.getElementById('result-label').textContent = data.risk_label;

    // Probability
    const probVal = document.getElementById('prob-value');
    probVal.textContent = data.probability + '%';
    probVal.className = 'prob-value ' + cls;

    const probBar = document.getElementById('prob-bar');
    probBar.className = 'probability-bar-fill ' + cls;
    probBar.style.width = '0%';
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            probBar.style.width = data.probability + '%';
        });
    });

    // All models
    const grid = document.getElementById('models-grid');
    grid.innerHTML = '';
    for (const [name, info] of Object.entries(data.all_models)) {
        const modelCls = info.prediction === 0 ? 'safe' : 'danger';
        const icon = name === 'XGBoost' ? '🚀' : name === 'Random Forest' ? '🌲' : '📐';
        grid.innerHTML += `
            <div class="model-result-card">
                <div class="model-result-name">${icon} ${name}</div>
                <div class="model-result-prob" style="color:${info.prediction === 0 ? 'var(--accent-green)' : 'var(--accent-coral)'}">${info.probability}%</div>
                <div class="model-result-verdict ${modelCls}">${info.prediction === 0 ? '✓ Low Risk' : '⚠ High Risk'}</div>
            </div>
        `;
    }

    // Risk flags
    const flagsList = document.getElementById('flags-list');
    flagsList.innerHTML = '';
    if (data.flags.length === 0) {
        flagsList.innerHTML = '<div class="flag-item no-risk"><span class="flag-icon">✅</span><span class="flag-text">No major risk factors identified</span></div>';
    } else {
        data.flags.forEach(f => {
            flagsList.innerHTML += `<div class="flag-item"><span class="flag-icon">${f.icon}</span><span class="flag-text">${f.text}</span></div>`;
        });
    }
}

/* ── Graph Filters ─────────────────────────────────────────── */
function initGraphFilters() {
    const btns = document.querySelectorAll('.filter-btn');
    const cards = document.querySelectorAll('.graph-card');
    if (!btns.length) return;

    btns.forEach(btn => {
        btn.addEventListener('click', () => {
            btns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const filter = btn.dataset.filter;

            cards.forEach(card => {
                if (filter === 'all' || card.dataset.category === filter) {
                    card.classList.remove('hidden-card');
                } else {
                    card.classList.add('hidden-card');
                }
            });
        });
    });
}

/* ── Lightbox ──────────────────────────────────────────────── */
function initLightbox() {
    const lightbox = document.getElementById('lightbox');
    if (!lightbox) return;

    const lbImage = document.getElementById('lightbox-image');
    const lbTitle = document.getElementById('lightbox-title');
    const lbDesc = document.getElementById('lightbox-desc');
    const lbClose = document.getElementById('lightbox-close');
    const lbBackdrop = document.getElementById('lightbox-backdrop');
    const lbPrev = document.getElementById('lightbox-prev');
    const lbNext = document.getElementById('lightbox-next');

    const cards = document.querySelectorAll('.graph-card');
    let currentIndex = 0;

    function openLightbox(index) {
        const card = cards[index];
        if (!card) return;
        currentIndex = index;
        const img = card.querySelector('.graph-image');
        const title = card.querySelector('.graph-title');
        const desc = card.querySelector('.graph-description');

        lbImage.src = img.src;
        lbImage.alt = img.alt;
        lbTitle.textContent = title ? title.textContent : '';
        lbDesc.textContent = desc ? desc.textContent : '';
        lightbox.classList.add('active');
        document.body.style.overflow = 'hidden';
    }

    function closeLightbox() {
        lightbox.classList.remove('active');
        document.body.style.overflow = '';
    }

    cards.forEach((card, i) => {
        card.querySelector('.graph-image-wrap')?.addEventListener('click', () => openLightbox(i));
    });

    lbClose?.addEventListener('click', closeLightbox);
    lbBackdrop?.addEventListener('click', closeLightbox);

    lbPrev?.addEventListener('click', () => {
        const prev = (currentIndex - 1 + cards.length) % cards.length;
        openLightbox(prev);
    });
    lbNext?.addEventListener('click', () => {
        const next = (currentIndex + 1) % cards.length;
        openLightbox(next);
    });

    document.addEventListener('keydown', (e) => {
        if (!lightbox.classList.contains('active')) return;
        if (e.key === 'Escape') closeLightbox();
        if (e.key === 'ArrowLeft') lbPrev?.click();
        if (e.key === 'ArrowRight') lbNext?.click();
    });
}
