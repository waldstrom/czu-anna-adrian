/* Independent startup recovery: this file must load before the main interface. */
(function () {
  'use strict';
  var phase = 'loading';
  var timer;

  function finish() {
    clearTimeout(timer);
    window.removeEventListener('error', onError, true);
    window.removeEventListener('unhandledrejection', onRejection);
  }

  function element(tag, text, className) {
    var node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function fail(message, detail) {
    if (phase === 'ready' || phase === 'failed') return;
    phase = 'failed';
    finish();
    var content = document.getElementById('step-content');
    if (!content) return;
    var card = element('section', '', 'card');
    card.id = 'startup-error';
    card.setAttribute('role', 'alert');
    card.appendChild(element('span', 'Startup needs attention', 'eyebrow'));
    card.appendChild(element('h1', 'The workspace could not start'));
    card.appendChild(element('p', message || 'The browser could not open the validation interface.', 'page-description'));
    card.appendChild(element('p', 'Reload the page. If it still does not open, update the feature branch, restart the Studio launcher, and press Ctrl+Shift+R.'));
    var button = element('button', 'Reload workspace', 'button primary');
    button.id = 'startup-reload';
    button.type = 'button';
    button.addEventListener('click', function () { window.location.reload(); });
    card.appendChild(button);
    if (detail) {
      var details = element('details', '', 'section-gap');
      details.appendChild(element('summary', 'Technical details'));
      var pre = element('pre', String(detail).slice(0, 4000));
      pre.style.whiteSpace = 'pre-wrap';
      pre.style.overflowWrap = 'anywhere';
      details.appendChild(pre);
      card.appendChild(details);
    }
    content.textContent = '';
    content.appendChild(card);
    var status = document.getElementById('save-status');
    if (status) status.textContent = 'Startup needs attention';
    var footer = document.getElementById('step-footer');
    if (footer) footer.textContent = '';
  }

  function onError(event) {
    var target = event.target;
    if (target && target.tagName === 'SCRIPT') {
      fail('The browser could not load the interface code.',
        'Script load failed: ' + target.getAttribute('src') + '. Check the browser console for a blocked request or incorrect JavaScript content type.');
    } else if (event.message) {
      fail('The interface stopped while opening the workspace.',
        event.message + (event.filename ? '\n' + event.filename + ':' + event.lineno : ''));
    }
  }

  function onRejection(event) {
    var reason = event.reason;
    fail('The interface stopped while opening the workspace.',
      reason && reason.message ? reason.message : String(reason));
  }

  window.StudioStartup = {
    started: function () { phase = 'starting'; clearTimeout(timer); },
    ready: function () { phase = 'ready'; finish(); },
    fail: fail
  };
  window.addEventListener('error', onError, true);
  window.addEventListener('unhandledrejection', onRejection);
  timer = setTimeout(function () {
    fail('The interface did not finish loading.',
      'The main script did not start its connection to the local service within 15 seconds.');
  }, 15000);
}());
