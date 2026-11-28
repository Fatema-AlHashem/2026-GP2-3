'use strict';

const loading = document.querySelector('#loading');
function showLoading() { loading.hidden = false; }
window.addEventListener('pageshow', () => { loading.hidden = true; });
document.querySelectorAll('.period a').forEach(link => link.addEventListener('click', event => {
    if (!event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) showLoading();
}));
document.querySelector('[name=camera]')?.addEventListener('change', event => {
    showLoading();
    event.target.form.requestSubmit();
});
const collator = new Intl.Collator('en', {numeric: true, sensitivity: 'base'});
document.querySelectorAll('th [data-sort]').forEach(button => {
    button.addEventListener('click', () => {
        const header = button.closest('th');
        const table = header.closest('table');
        const direction = header.getAttribute('aria-sort') === 'ascending' ? -1 : 1;
        const body = table.tBodies[0];
        const rows = Array.from(body.rows);
        function value(row) {
            const cell = row.cells[header.cellIndex];
            return cell.dataset.value ?? cell.textContent.trim();
        }
        rows.sort((a, b) => {
            const left = value(a), right = value(b);
            if (left === 'N/A' || right === 'N/A') return Number(left === 'N/A') - Number(right === 'N/A');
            return direction * (button.dataset.sort === 'number' ? Number(left) - Number(right) : collator.compare(left, right));
        });
        table.querySelector('[aria-sort]')?.removeAttribute('aria-sort');
        header.setAttribute('aria-sort', direction === 1 ? 'ascending' : 'descending');
        body.append(...rows);
    });
});
document.querySelector('#behavior-order')?.addEventListener('change', event => {
    const list = document.querySelector('.behaviors');
    const direction = event.target.value === 'asc' ? 1 : -1;
    list.append(...Array.from(list.children).sort((a, b) => direction * (a.dataset.count - b.dataset.count)));
});
document.querySelectorAll('[data-detail]').forEach(row => {
    row.addEventListener('click', () => document.getElementById(row.dataset.detail).showModal());
});
