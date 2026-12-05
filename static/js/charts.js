// Class distribution chart (Chart.js). Data comes from the real dataset folders.
function renderClassDistribution(canvasId, data) {
  const el = document.getElementById(canvasId);
  if (!el || typeof Chart === 'undefined' || !data || !data.labels.length) return;
  new Chart(el, {
    type: 'bar',
    data: {
      labels: data.labels,
      datasets: [
        { label: 'Train', data: data.train, backgroundColor: '#2f9bff', borderRadius: 8, maxBarThickness: 64 },
        { label: 'Test', data: data.test, backgroundColor: '#9fd0ff', borderRadius: 8, maxBarThickness: 64 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 900, easing: 'easeOutQuart' },
      plugins: { legend: { position: 'bottom', labels: { usePointStyle: true } } },
      scales: {
        y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: '#eef3fa' } },
        x: { grid: { display: false } },
      },
    },
  });
}
