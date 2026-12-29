// Polish, informal (ty), sentence case. Terms follow the shared Polish glossary of the plugin family: płyta (plate),
// stół (bed), obiekt, część, rozmieść (arrange), wypełnij (fill), odstęp, obrót, orientacja, wieża czyszcząca,
// brim, skirt, podpory, kolejność drukowania „Według obiektu”, cięcie (slicing), ustawienia drukarki.
// Polish has three integer plural forms (1 plik, 2 pliki, 5 plików), so this table uses its own three-form rule
// (CLDR, Intl.PluralRules) instead of the shared one/other `plural`.
import { megabytes } from './size';
import type { Cause, Num, Plural, Strings } from './messages';

const rules = new Intl.PluralRules('pl-PL');
/** The form of a word for `n`: one (1), few (2–4, 22–24, …) or many (0, 5–21, 25, …). Counts here are whole numbers. */
export const plPlural = (n: number, one: string, few: string, many: string): string => {
  const form = rules.select(n);
  return form === 'one' ? one : form === 'few' ? few : many;
};

export function pl(num: Num, _plural: Plural): Strings {
  const p = plPlural;
  const obiekty = (n: number) => num(n) + ' ' + p(n, 'obiekt', 'obiekty', 'obiektów');
  return {
    title: 'Organizer',
    sub: 'Shape-Aware Arrange: rozmieszcza i wypełnia płytę według konturu każdej części.',
    spacingLabel: 'Odstęp między częściami',
    spacingHelp:
      'Odstęp zachowywany między konturem każdej części widzianym z góry, krawędzią stołu i obszarami wykluczonymi. Gdy płyta drukuje się obiekt po obiekcie, prześwit ekstrudera w Orca może go zwiększyć; wynik o tym informuje.',
    goHelp: 'Rozmieszcza obiekty z płyty i niczego nie dodaje. Wynik to nowy plik; twój projekt się nie zmieni.',
    fillHelp: 'Rozmieszcza oryginały, a następnie dodaje na zmianę do 300 kopii części, które się zmieściły. Pozostałe części są na osobnej liście.',
    busyHint: 'Trwa operacja. Poczekaj na jej zakończenie lub ją anuluj, aby zmienić te ustawienia.',
    adv: 'Zaawansowane',
    advMeta: 'obrót, kopie, margines',
    help: 'Jak to działa',
    result: 'Wynik',
    nothingYet: 'Nic jeszcze nie rozmieszczono',
    nothingYetText: 'Rozmieść układa obiekty z płyty według ich rzeczywistego konturu. Wypełnij dodaje potem kopie, aż nic więcej się nie zmieści. Wynik to nowy plik; twój projekt się nie zmieni.',
    again: 'Nowe rozmieszczenie',
    statusOffline: 'Brak odpowiedzi',
    statusProblem: 'Brak projektu',
    statusReading: 'Wczytywanie…',
    rotationLabel: 'Obrót',
    optAuto: 'Dowolny kąt',
    optRight: 'Zachowaj kąt lub wyrównaj do osi stołu',
    copiesLabel: 'Maksymalna liczba kopii przy wypełnianiu',
    copiesHelp: 'Wypełnianie kończy się po tylu kopiach albo wcześniej, gdy płyta jest pełna. Zostaw puste, aby wypełnić płytę (do 300).',
    copiesEmpty: 'Do pełna',
    marginErr: 'Wpisz od 0 do 50 mm z najwyżej jednym miejscem po przecinku.',
    marginLabel: 'Margines od krawędzi stołu',
    marginHelp: 'Dodatkowe wolne miejsce wzdłuż każdej krawędzi stołu, oprócz odstępu, aby zmieścił się skirt lub brim. 0 mm zachowuje zwykły układ (do 50 mm).',
    optKeep: 'Nie obracaj',
    rotationHelp: 'Dowolny kąt sprawdza ustawienia co 1°. Wyrównanie do osi zachowuje bieżący kąt lub ustawia 0°, 90°, 180° albo 270° względem stołu. Nie obracaj zachowuje bieżący kąt.',
    cancel: 'Anuluj',
    cancelPending: 'Anulowanie…',
    open: 'Otwórz w OrcaSlicer',
    openAgain: 'Otwórz ponownie',
    copy: 'Kopiuj ścieżkę',
    retry: 'Spróbuj ponownie',
    retrying: 'Ponawianie…',
    foot: 'Brim, podpory i skirt nie są uwzględniane. Przed drukiem sprawdź płytę.',
    barLabel: 'Postęp',
    loadingLabel: 'Wczytywanie projektu',
    go: (a) => 'Rozmieść płytę ' + a.plate,
    fill: (a) => 'Wypełnij płytę ' + a.plate,
    goNone: 'Rozmieść bieżącą płytę',
    fillNone: 'Wypełnij bieżącą płytę',
    untitled: 'bez nazwy',
    untitledProject: 'Projekt bez nazwy',
    ref: (a) => a.name + ', płyta ' + a.plate,
    sep: ': ',
    list: ', ',
    ctx: (a) => a.name + ' · wybrana płyta ' + a.plate + (a.objects == null ? '' : ' · ' + obiekty(a.objects) + ' w projekcie'),
    ctxProblem: 'Nie można odczytać projektu. Otwórz projekt w OrcaSlicer i spróbuj ponownie.',
    reading: 'Wczytywanie projektu…',
    emptyProject: 'W projekcie nie znaleziono obiektów. Najpierw dodaj części na płytę.',
    starting: 'Uruchamianie…',
    spacingErr: 'Wpisz odstęp 0 mm lub większy.',
    spacingPasteErr: 'Wklej liczbę w milimetrach z maksymalnie trzema miejscami po przecinku. Opcjonalnie dodaj jednostkę mm.',
    stale: (a) => 'Poniższa operacja dotyczy: ' + a.ref + ', a nie bieżącego wyboru.',
    offline: 'Organizer nie odpowiada.',
    offlineHelp: 'Sprawdź, czy jest włączony w oknie Wtyczki w OrcaSlicer. Ponawianie odbywa się automatycznie.',
    bridgeMissing: 'Oczekiwanie na połączenie z OrcaSlicer. Otwórz Organizer w OrcaSlicer. Panel automatycznie wznowi połączenie.',
    launchMissing: 'Wtyczka nie potwierdziła rozpoczęcia. Przed ponownym uruchomieniem sprawdź zapisane kopie.',
    checkRun: 'Sprawdź stan',
    phase: {
      read: 'Wczytywanie projektu…',
      footprint: 'Mierzenie konturów części',
      place: 'Rozmieszczanie części',
      patterns: 'Sprawdzanie powtarzalnych wzorów',
      fill: 'Dodawanie kopii',
    },
    plateLabel: (a) => 'Płyta ' + a.plate,
    countShort: (a) => num(a.i + 1) + ' z ' + num(a.n),
    count: (a) =>
      a.n != null
        ? num(a.i + 1) + ' z ' + num(a.n) + (a.subject ? ' · ' + a.subject : '')
        : 'Dodano ' + num(a.count ?? 0) + ' ' + p(a.count ?? 0, 'kopię', 'kopie', 'kopii'),
    cancelling: (a) => a.ref + ': anulowanie…',
    cancelled: (a) => a.ref + ': anulowano. Nie zapisano ani nie otwarto rozmieszczonej kopii.',
    cancelRemaining: (a) => a.ref + ': anulowano. Pozostał plik tymczasowy w',
    retryCleanup: 'Ponów usuwanie pliku',
    saving: (a) => a.ref + ': zapisywanie rozmieszczonej kopii…',
    act: { arrange: 'rozmieścić', fill: 'wypełnić' },
    failed: (a) => a.ref + ': nie udało się ' + a.act + '.',
    startFailed: (a) => 'Nie można uruchomić: ' + a.why,
    next: 'Następny krok: ',
    detailsLabel: 'Szczegóły techniczne',
    detailsCopy: 'Kopiuj',
    detailsCopied: 'Skopiowano',
    err: {
      bad_number: ['Odstęp musi być liczbą równą 0 mm lub większą.', 'Wpisz wartość, np. 2, i spróbuj ponownie.'],
      bad_step: [
        'Krok obrotu musi być liczbą równą 0° lub większą.',
        'Użyj kroku, np. 15, albo 0, aby zachować orientację każdej części, i spróbuj ponownie.',
      ],
      bad_res: ['Rozmiar siatki musi być liczbą większą od 0 mm.', 'Użyj rozmiaru siatki, np. ' + num(0.5) + ', i spróbuj ponownie.'],
      bad_copies: (a: { max: number }): Cause => [
        'Liczba kopii musi być liczbą całkowitą od 1 do ' + num(a.max) + '.',
        'Wpisz liczbę kopii, np. 10, albo zostaw pole puste, aby wypełnić płytę, i spróbuj ponownie.',
      ],
      bad_rotation: ['Obrót może zachować kąt, wyrównać do osi stołu lub dopuścić dowolny kąt.', 'Wybierz jedną z trzech opcji.'],
      selection_changed: ['Wybrany projekt lub płyta uległy zmianie.', 'Sprawdź bieżący wybór i kliknij ponownie.'],
      no_model: ['Plik projektu nie zawiera modelu 3D.', 'Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.'],
      bad_unit: (a: { unit: string }): Cause => [
        'Projekt używa jednostki ' + a.unit + '; rozmieszczać można tylko w milimetrach.',
        'Przelicz model na milimetry w OrcaSlicer, zapisz go i spróbuj jeszcze raz.',
      ],
      no_build: ['Plik projektu nie zawiera sekcji build.', 'Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.'],
      bad_settings: (a: { whole?: boolean }): Cause => [
        a.whole ? 'Plik projektu zawiera ustawienie, które nie jest liczbą.' : 'Projekt zawiera nieprawidłowe ustawienie.',
        'Zapisz projekt ponownie w OrcaSlicer i spróbuj jeszcze raz.',
      ],
      build_layout: [
        'Układu pliku projektu nie da się bezpiecznie edytować.',
        'Zapisz projekt ponownie w OrcaSlicer (plik zostanie zapisany od nowa) i spróbuj jeszcze raz.',
      ],
      plate_missing: (a: { plate: number }): Cause => [
        'Płyty ' + a.plate + ' nie ma na liście płyt projektu.',
        'Wybierz istniejącą płytę i spróbuj jeszcze raz.',
      ],
      plate_gone: (a: { plate: number; plates: number }): Cause => [
        'Płyta ' + a.plate + ' nie istnieje: projekt ma ' + a.plates + ' ' + p(a.plates, 'płytę', 'płyty', 'płyt') + '.',
        'Wybierz jedną z istniejących płyt i spróbuj jeszcze raz.',
      ],
      plate_locked: (a: { plate: number }): Cause => ['Płyta ' + a.plate + ' jest zablokowana w OrcaSlicer.', 'Odblokuj płytę w OrcaSlicer i spróbuj jeszcze raz.'],
      plate_empty: (a: { plate: number }): Cause => ['Płyta ' + a.plate + ' nie ma obiektów do druku.', 'Wybierz inną płytę albo dodaj na nią części.'],
      bed_small: (a: { res: number }): Cause => [
        'Stół jest mniejszy niż siatka ' + num(a.res) + ' mm, na której rozmieszczane są części.',
        'Sprawdź kształt stołu drukarki w OrcaSlicer.',
      ],
      spacing_large: (a: { spacing: number; limit: number }): Cause => [
        'Przy odstępie ' + num(a.spacing) + ' mm na tym stole nie zostaje miejsca.',
        'Wpisz odstęp mniejszy niż ' + num(a.limit) + ' mm i spróbuj ponownie.',
      ],
      bad_margin: (a: { max: number }): Cause => [
        'Margines od krawędzi stołu musi być liczbą od 0 do ' + num(a.max) + ' mm.',
        'Wpisz margines, np. 5, albo 0, aby go nie stosować, i spróbuj ponownie.',
      ],
      margin_large: (a: { margin: number; limit: number }): Cause => [
        'Przy marginesie ' + num(a.margin) + ' mm na tym stole nie zostaje miejsca.',
        'Wpisz margines mniejszy niż ' + num(a.limit) + ' mm albo mniejszy odstęp i spróbuj ponownie.',
      ],
      clearance_large: (a: { clearance: number; limit: number }): Cause => [
        'Płyta drukuje się „Według obiektu”, a promień prześwitu ekstrudera drukarki wynoszący ' + num(a.clearance) + ' mm nie zostawia miejsca na tym stole.',
        'Ustaw w ustawieniach drukarki promień prześwitu ekstrudera mniejszy niż ' + num(a.limit) + ' mm albo drukuj „Według warstwy” i spróbuj ponownie.',
      ],
      missing_requirements: (a: { names: string }): Cause => [
        'Rozmieść i Wypełnij wymagają pakietów ' + a.names + ', których nie udało się wczytać.',
        'Zainstaluj ponownie wtyczkę z Orca Cloud, uruchom ponownie OrcaSlicer i spróbuj jeszcze raz.',
      ],
      unexpected: ['Wystąpił nieoczekiwany błąd.', 'Spróbuj ponownie. Jeśli to się powtarza, szczegóły poniżej pomogą ustalić przyczynę.'],
    },
    saveBusy: 'Inne okno korzysta z folderu kopii. Gdy skończy, ponów rozmieszczanie lub wypełnianie płyty.',
    saveFailed: (a) => a.ref + ': nie udało się zapisać rozmieszczonej kopii.\nNiczego nie otwarto; wcześniejsze kopie się nie zmieniły.',
    res: {
      placed: (a) => 'Rozmieszczono ' + obiekty(a.placed) + '.',
      added: (a) =>
        'Wypełniono płytę: dodano ' + num(a.added) + ' ' + p(a.added, 'kopię', 'kopie', 'kopii') + (a.per ? ' (' + a.per + ').' : '.'),
      limit: (a) => 'Zatrzymano na limicie ' + num(a.max) + ' kopii.',
      tower: 'Zostawiono wolny szacowany obszar na wieżę czyszczącą, razem z brimem. Jej rzeczywisty rozmiar będzie znany dopiero po cięciu: sprawdź go w Orca.',
      clearance: (a) =>
        'Kolejność drukowania to „Według obiektu”: zachowano ' + num(a.clearance) + ' mm prześwitu XY między częściami. Wysokość i kolejność obiektów nadal sprawdza Orca.',
      keep: 'Obrót był wyłączony: każda część zachowała swoją orientację.',
      right: 'Części zachowały kąt lub zostały wyrównane do osi stołu.',
      unplaced: (a) => 'Nie zmieściły się (przeniesione nad płytę): ' + a.names,
    },
    resWhat: {
      arrange: (a: { plate: number }) => 'Płyta ' + a.plate + ' rozmieszczona',
      fill: (a: { plate: number }) => 'Płyta ' + a.plate + ' wypełniona',
    },
    checkTitle: 'Sprawdź przed drukiem',
    open_: {
      asked: 'Poproszono OrcaSlicer o otwarcie tej kopii w nowym oknie, chyba że włączony jest tryb jednej instancji.',
      dirty: 'Jeśli kopia się nie otworzyła, zapisz lub odrzuć zmiany w OrcaSlicer, a potem otwórz ją ręcznie.',
      later: 'Zakończono, gdy panel był zamknięty. Kopia nie jest jeszcze otwarta.',
      failed: 'Nie udało się otworzyć automatycznie. Otwórz plik ręcznie.',
      none: 'Nie znaleziono OrcaSlicer, aby otworzyć kopię. Otwórz plik ręcznie.',
    },
    copied: 'Skopiowano ścieżkę.',
    close: 'Zamknij',
    savedTitle: 'Zapisane kopie',
    savedRecovery: 'Folder odzyskiwania',
    savedBusy: 'Zamknij inne okna OrcaSlicer, aby sprawdzić, które kopie można przenieść.',
    savedUnavailable: 'Nie udało się sprawdzić zapisanych kopii. Sprawdź dostęp do folderu wtyczki i spróbuj ponownie.',
    savedChanged: 'Lista dostępnych kopii uległa zmianie. Sprawdź ją i potwierdź ponownie.',
    savedMeta: (a) => num(a.count) + ' ' + p(a.count, 'kopia', 'kopie', 'kopii') + ', ' + num(megabytes(a.bytes)) + ' MB',
    savedText: (a) =>
      'Kopie starsze niż ' + num(a.days) + ' ' + p(a.days, 'dzień', 'dni', 'dni') + ' można przenieść do folderu odzyskiwania. Otwarty projekt i ostatnia poprawnie utworzona kopia pozostaną tutaj. Najpierw sprawdź zmiany.',
    savedRemove: (a) => 'Przenieś kopie starsze niż ' + num(a.days) + ' ' + p(a.days, 'dzień', 'dni', 'dni') + ' (' + num(a.old) + ')',
    savedNone: (a) => 'Nie ma kopii starszych niż ' + num(a.days) + ' ' + p(a.days, 'dzień', 'dni', 'dni') + ', które można przenieść.',
    savedConfirmTitle: 'Przenieść stare kopie?',
    savedConfirmText: (a) =>
      'Przenieść ' + num(a.old) + ' ' + p(a.old, 'kopię', 'kopie', 'kopii') + ' starsze niż ' + num(a.days) + ' ' + p(a.days, 'dzień', 'dni', 'dni') + ' (' + num(megabytes(a.bytes)) + ' MB) do folderu odzyskiwania wtyczki? Aby zwolnić miejsce na dysku, ręcznie usuń pliki z tego folderu.',
    savedConfirm: 'Przenieś',
    savedKeep: 'Zachowaj',
    savedRemoved: (a) => 'Przeniesiono ' + num(a.count) + ' ' + p(a.count, 'kopię', 'kopie', 'kopii') + ' (' + num(megabytes(a.bytes)) + ' MB).',
    savedFailed: (a) => 'Nie udało się przenieść ' + num(a.failed) + ' ' + p(a.failed, 'kopii', 'kopii', 'kopii') + '. Zamknij otwarte kopie i spróbuj ponownie.',
    savedNothing: 'Nic nie przeniesiono.',
    notifications: 'Powiadomienia',
    copyFail: 'Błąd kopiowania. Ścieżka zaznaczona. Użyj Ctrl+C. Na Macu ⌘C.',
    req: 'Wymagania',
    reqBlocked: (a: { names: string }) => 'Rozmieść i Wypełnij są wyłączone: nie udało się wczytać ' + a.names + '. Zobacz Wymagania poniżej.',
    reqMissing: 'Nie znaleziono',
    reqWhy: 'Potrzebne do pomiaru konturów części.',
    reqFix: 'OrcaSlicer instaluje je razem z wtyczką. Zainstaluj ponownie wtyczkę z Orca Cloud, aby OrcaSlicer znów zainstalował jej pakiety, a potem uruchom ponownie OrcaSlicer.',
    reqCheck: 'Sprawdź ponownie',
    reqChecking: 'Sprawdzanie…',
  };
}
