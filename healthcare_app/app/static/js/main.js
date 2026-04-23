// HeartCare AI – Main JavaScript

// ── Navbar scroll effect ─────────────────────────────────────────────────
const navbar = document.querySelector('.hc-navbar');
if (navbar) {
  window.addEventListener('scroll', () => {
    navbar.classList.toggle('scrolled', window.scrollY > 20);
  });
}

// ── Auto-dismiss flash alerts ────────────────────────────────────────────
document.querySelectorAll('.hc-alert').forEach(alert => {
  setTimeout(() => {
    const bsAlert = new bootstrap.Alert(alert);
    bsAlert.close();
  }, 5000);
});

// ── Scroll-reveal using IntersectionObserver ─────────────────────────────
const fadeItems = document.querySelectorAll('.fade-up');
if (fadeItems.length) {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((e, i) => {
      if (e.isIntersecting) {
        setTimeout(() => e.target.classList.add('visible'), i * 80);
        observer.unobserve(e.target);
      }
    });
  }, { threshold: 0.1 });
  fadeItems.forEach(el => observer.observe(el));
}

// ── Animate confidence bars ───────────────────────────────────────────────
function animateBars() {
  document.querySelectorAll('.confidence-fill').forEach(bar => {
    const target = bar.dataset.width || '0';
    bar.style.width = '0%';
    setTimeout(() => { bar.style.width = target + '%'; }, 300);
  });
}
window.addEventListener('load', animateBars);

// ── Animated counters ─────────────────────────────────────────────────────
function animateCounter(el) {
  const target = parseInt(el.dataset.target || el.textContent, 10);
  if (isNaN(target)) return;
  const duration = 1500;
  const step = target / (duration / 16);
  let current = 0;
  const timer = setInterval(() => {
    current += step;
    if (current >= target) { current = target; clearInterval(timer); }
    el.textContent = Math.floor(current).toLocaleString();
  }, 16);
}

const counterObserver = new IntersectionObserver((entries) => {
  entries.forEach(e => {
    if (e.isIntersecting) {
      animateCounter(e.target);
      counterObserver.unobserve(e.target);
    }
  });
});
document.querySelectorAll('[data-counter]').forEach(el => counterObserver.observe(el));

// ── Tooltip initialization ────────────────────────────────────────────────
document.querySelectorAll('[data-bs-toggle="tooltip"]')
  .forEach(el => new bootstrap.Tooltip(el));

// ── Prediction form validation ─────────────────────────────────────────────
const predictForm = document.getElementById('prediction-form');
if (predictForm) {
  predictForm.addEventListener('submit', function(e) {
    if (!this.checkValidity()) {
      e.preventDefault(); e.stopPropagation();
      this.classList.add('was-validated');
    } else {
      const btn = this.querySelector('[type="submit"]');
      if (btn) {
        btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing...';
        btn.disabled = true;
      }
    }
  });
}

// ── Range input live display ───────────────────────────────────────────────
document.querySelectorAll('input[type="range"]').forEach(range => {
  const display = document.getElementById(range.id + '_display');
  if (display) {
    display.textContent = range.value;
    range.addEventListener('input', () => display.textContent = range.value);
  }
});

// ── Print page ────────────────────────────────────────────────────────────
window.printPage = function() { window.print(); };
