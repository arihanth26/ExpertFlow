// Results page: filters for the all-measures table.
const table = document.getElementById('all-measures');
if (table) {
  const sels = [...document.querySelectorAll('[data-filter]')];
  const count = document.getElementById('filter-count');
  const apply = () => {
    const f = Object.fromEntries(sels.map((s) => [s.dataset.filter, s.value]));
    let n = 0;
    table.querySelectorAll('tbody tr').forEach((tr) => {
      const show = Object.entries(f).every(([k, v]) => !v || tr.dataset[k] === v);
      tr.hidden = !show;
      if (show) n += 1;
    });
    count.textContent = `${n} rows shown`;
  };
  sels.forEach((s) => s.addEventListener('change', apply));
  apply();
}
