// Sidebar toggle for small screens
(function () {
  const sidebar = document.getElementById('sidebar');
  const backdrop = document.getElementById('backdrop');
  const button = document.getElementById('menuBtn');
  if (!sidebar || !button) return;

  function setOpen(open) {
    sidebar.classList.toggle('open', open);
    backdrop.classList.toggle('show', open);
    button.setAttribute('aria-expanded', open ? 'true' : 'false');
  }
  button.addEventListener('click', () => setOpen(!sidebar.classList.contains('open')));
  backdrop.addEventListener('click', () => setOpen(false));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setOpen(false); });
})();
