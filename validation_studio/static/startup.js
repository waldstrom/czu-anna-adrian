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
    if (!content) {
      phase = 'waiting-for-document';
      setTimeout(function () { if (phase === 'waiting-for-document') fail(message, detail); }, 50);
      return;
    }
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
    var diagnostic = element('a', 'Open startup diagnostics', 'button');
    diagnostic.href = '/diagnostics';
    diagnostic.target = '_blank';
    diagnostic.rel = 'noopener';
    diagnostic.style.marginLeft = '8px';
    card.appendChild(diagnostic);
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
      'The main script did not start within 15 seconds. A blocked stylesheet or script can prevent initialization. Open startup diagnostics to verify the running code folder, version, and interface files.');
  }, 15000);
}());
