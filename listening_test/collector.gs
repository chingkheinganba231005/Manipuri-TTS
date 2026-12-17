/**
 * Collects the listening test's answers in a Google Sheet.
 *
 * Setup (about 5 minutes, once):
 *  1. Create a new Google Sheet (sheets.new), name it "Manipuri listening test".
 *  2. Extensions > Apps Script. Delete what is there, paste this whole file, press Save.
 *  3. Deploy > New deployment > the gear icon > Web app.
 *     Execute as: Me.  Who has access: Anyone.  Press Deploy and allow access when asked.
 *  4. Copy the Web app URL (it ends in /exec) and paste it as COLLECT_URL in the publish notebook.
 *
 * Every finished test adds one row to the sheet "answers". To score them: File > Download >
 * Comma-separated values (.csv), then
 *     python scripts/listening_test.py score --responses answers.csv
 * Opening the /exec URL in a browser shows how many answers have arrived.
 */

const SHEET = 'answers';
const HEADER = ['received', 'session', 'group', 'first_language', 'reads_meitei_mayek', 'listening_with',
                'ratings', 'attention', 'comment', 'json'];

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const raw = e && e.postData ? e.postData.contents : '';
    if (!raw || raw.length > 100000) throw new Error('empty or too large');
    const d = JSON.parse(raw);
    if (!d.session || !Array.isArray(d.trials)) throw new Error('not a listening test answer');
    const sh = sheet_();
    const s = d.screening || {};
    const att = d.attention ? 'nat ' + d.attention.nat + ', pron ' + d.attention.pron : '';  // text, so Sheets does not read it as a date
    sh.appendRow([new Date(), safe_(d.session), Number(d.group), safe_(s.l1), safe_(s.reads_mm), safe_(s.device),
                  d.trials.length, safe_(att), safe_(d.comment), raw]);
    return reply_({ ok: true });
  } catch (err) {
    return reply_({ ok: false, error: String(err) });
  } finally {
    lock.releaseLock();
  }
}

function doGet() {
  const n = Math.max(sheet_().getLastRow() - 1, 0);
  return ContentService.createTextOutput('The listening test collector is running. Answers so far: ' + n);
}

function sheet_() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const sh = ss.getSheetByName(SHEET) || ss.insertSheet(SHEET);
  if (sh.getLastRow() === 0) sh.appendRow(HEADER);
  return sh;
}

// keep listeners' text from being read as a spreadsheet formula
function safe_(v) {
  const s = v === undefined || v === null ? '' : String(v).slice(0, 2000);
  return /^[=+\-@]/.test(s) ? "'" + s : s;
}

function reply_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
