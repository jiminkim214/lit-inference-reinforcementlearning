const ask = document.querySelector('#ask');
if (ask) {
  function filter(group) {
    for (const label of ask.querySelectorAll('[data-set]')) {
      label.hidden = group != null && label.dataset.set !== group;
      if (label.hidden) label.querySelector('input').checked = false;
    }
    for (const button of document.querySelectorAll('[data-group]')) {
      button.setAttribute('aria-pressed', button.dataset.group === group);
    }
    updateAsk();
  }
  function updateAsk() {
    const card = ask.querySelector('[name=card]:checked');
    const target = ask.querySelector('[name=target]:checked');
    document.querySelector('#submit-ask').textContent = card && target
      ? 'Ask P' + target.value + ' for ' + card.parentElement.textContent : 'Ask for card';
  }
  for (const button of document.querySelectorAll('[data-group]')) {
    if (!ask.querySelector('[data-set="' + button.dataset.group + '"]')) button.disabled = true;
    button.onclick = () => filter(button.getAttribute('aria-pressed') === 'true' ? null : button.dataset.group);
  }
  ask.onchange = updateAsk;
  document.querySelector('#reset').onclick = () => filter(null);
}
const claim = document.querySelector('#claim');
if (claim) {
  const owners = document.querySelector('#owners');
  const hand = JSON.parse(owners.dataset.hand);
  const sets = JSON.parse(owners.dataset.sets);
  const hs = document.querySelector('#hs');
  const dialog = claim.querySelector('dialog');
  function fill() {
    owners.replaceChildren();
    const set = sets.find(s => s.id === Number(hs.value));
    set.cards.forEach((card,i) => {
      const label = document.createElement('label');
      label.textContent = card.name;
      const select = document.createElement('select');
      select.name = 'owner_' + i;
      select.required = true;
      if (hand.includes(card.id)) select.add(new Option('P0 (you)', '0'));
      else {
        select.add(new Option('Owner', ''));
        for (const p of [2,4]) select.add(new Option('P'+p, String(p)));
      }
      label.append(select);
      owners.append(label);
    });
  }
  hs.onchange = fill;
  fill();
  claim.onsubmit = event => {
    event.preventDefault();
    const cards = sets.find(s => s.id === Number(hs.value)).cards;
    document.querySelector('#review').textContent = cards.map((c,i) =>
      c.name + ' → P' + claim.elements['owner_'+i].value).join(' · ');
    dialog.showModal();
  };
  document.querySelector('#cancel').onclick = () => dialog.close();
  document.querySelector('#confirm').onclick = () => {
    dialog.close();
    claim.submit();
  };
}
for (const form of document.forms) {
  form.addEventListener('submit', event => {
    if (event.defaultPrevented || form === claim) return;
    if (form.dataset.pending) return event.preventDefault();
    form.dataset.pending = 'true';
    const button = form.querySelector('button:not([type=button])');
    if (button) button.textContent = form===ask ? 'Playing…' : 'Saving…';
  });
}
window.addEventListener('pageshow', event => {
  if (event.persisted) location.reload();
});
const advance = document.querySelector('#advance form');
if (advance) advance.requestSubmit();
