// Every user-visible string of the panel, in the seven supported languages: English and Brazilian Portuguese here,
// Spanish, German, Simplified Chinese, Polish and Russian in messages.<lang>.ts. The plugin's Python writes the English wording too
// (`text`); these tables are what the page shows when the structured `msg` is present.
// tests/english-parity.test.ts keeps the English entries equal to what Python produces; tests/messages.test.ts keeps
// every language complete (same keys, same arguments used, nothing left in English).
import { megabytes } from './size';
import { de } from './messages.de';
import { es } from './messages.es';
import { pl } from './messages.pl';
import { ru } from './messages.ru';
import { zhCN } from './messages.zh-CN';

export const LANGS = ['en', 'pt-BR', 'es', 'de', 'zh-CN', 'pl', 'ru'] as const;
export type Lang = (typeof LANGS)[number];
export type Num = (n: number) => string;
/** The form of a word for `n`, by the language's own plural rule. */
export type Plural = (n: number, one: string, other: string) => string;

/** [cause, next step] of an error the panel can explain. */
export type Cause = [string, string];

const one = (n: number, singular: string, plural: string): string => (n === 1 ? singular : plural);

function en(num: Num) {
  return {
    title: 'Organizer',
    sub: "Shape-Aware Arrange: fits and fills the plate by each part's outline.",
    spacingLabel: 'Spacing between parts',
    spacingHelp:
      "Gap kept between each part's top-down outline, the bed edge and excluded areas. When the plate prints one object at a time, Orca's extruder clearance can raise it; the result says so.",
    goHelp: "Fits the plate's objects and adds nothing. The result is a new file; your project is not changed.",
    fillHelp: 'Arranges the originals, then takes turns adding copies of parts that fit, up to 300 copies. Parts that did not fit are listed separately.',
    busyHint: 'A run is in progress. Wait for it to finish, or cancel it, to change these.',
    adv: 'Advanced',
    advMeta: 'rotation, copies, edge margin',
    help: 'How it works',
    result: 'Result',
    nothingYet: 'Nothing arranged yet',
    nothingYetText: "Arrange fits the plate's objects by their real outline. Fill then adds copies until nothing more fits. The result is a new file; your project is not changed.",
    again: 'New arrangement',
    statusOffline: 'No answer',
    statusProblem: 'No project',
    statusReading: 'Reading…',
    rotationLabel: 'Rotation',
    optAuto: 'Any angle',
    optRight: 'Keep angle or align to bed axes',
    copiesLabel: 'Most copies to add when filling',
    copiesHelp: 'Fill stops after this many copies, or sooner when the plate is full. Leave it empty to fill the plate (up to 300).',
    copiesEmpty: 'Until full',
    marginErr: 'Enter 0 to 50 mm with at most one decimal place.',
    marginLabel: 'Bed edge margin',
    marginHelp: 'Extra room kept free along every bed edge, on top of the spacing, so a skirt or brim fits. 0 mm keeps the usual layout (up to 50 mm).',
    optKeep: 'Do not rotate',
    rotationHelp: 'Any angle tries orientations in 1° steps. Axis alignment keeps the current angle or uses 0°, 90°, 180° or 270° relative to the bed. Do not rotate keeps the current angle.',
    cancel: 'Cancel',
    cancelPending: 'Cancelling…',
    open: 'Open in OrcaSlicer',
    openAgain: 'Open again',
    copy: 'Copy path',
    retry: 'Try again',
    retrying: 'Trying…',
    foot: 'Brims, supports and skirts are not counted. Check the plate before printing.',
    barLabel: 'Progress',
    loadingLabel: 'Loading the project',
    go: (a: { plate: number }) => 'Arrange plate ' + a.plate,
    fill: (a: { plate: number }) => 'Fill plate ' + a.plate,
    goNone: 'Arrange current plate',
    fillNone: 'Fill current plate',
    untitled: 'untitled',
    untitledProject: 'Untitled project',
    ref: (a: { name: string; plate: number }) => a.name + ', plate ' + a.plate,
    sep: ': ',
    list: ', ',
    ctx: (a: { name: string; plate: number; objects: number | null }) =>
      a.name + ' · plate ' + a.plate + ' selected' + (a.objects == null ? '' : ' · ' + num(a.objects) + ' ' + one(a.objects, 'object', 'objects') + ' in the project'),
    ctxProblem: 'Could not read the project. Open a project in OrcaSlicer, then try again.',
    reading: 'Reading project…',
    emptyProject: 'No objects found in the project. Add parts to a plate first.',
    starting: 'Starting…',
    spacingErr: 'Enter a spacing of 0 mm or more.',
    spacingPasteErr: 'Paste a number in millimetres with up to three decimal places. The only optional unit is mm.',
    stale: (a: { ref: string }) => 'The run below is for ' + a.ref + ', not the current selection.',
    offline: 'Organizer is not answering.',
    offlineHelp: 'Check that it is enabled under Plugins in OrcaSlicer. Retrying automatically.',
    bridgeMissing: 'Waiting for the OrcaSlicer connection. Open Organizer in OrcaSlicer. This panel will reconnect automatically.',
    launchMissing: 'The plugin did not confirm the start. Check saved copies before starting again.',
    checkRun: 'Check status',
    phase: {
      read: 'Reading the project…',
      footprint: 'Measuring part outlines',
      place: 'Placing parts',
      patterns: 'Trying repeating patterns',
      fill: 'Adding copies',
    } as Record<string, string>,
    plateLabel: (a: { plate: number }) => 'Plate ' + a.plate,
    countShort: (a: { i: number; n: number }) => num(a.i + 1) + ' of ' + num(a.n),
    count: (a: { i: number; n: number | null; count: number | null; subject: string }) =>
      a.n != null
        ? num(a.i + 1) + ' of ' + num(a.n) + (a.subject ? ' · ' + a.subject : '')
        : num(a.count ?? 0) + ' ' + one(a.count ?? 0, 'copy', 'copies') + ' added',
    cancelling: (a: { ref: string }) => a.ref + ': cancelling…',
    cancelled: (a: { ref: string }) => a.ref + ': cancelled. No arranged copy was saved or opened.',
    cancelRemaining: (a: { ref: string }) => a.ref + ': cancelled. A temporary file remains at',
    retryCleanup: 'Retry file removal',
    saving: (a: { ref: string }) => a.ref + ': saving the arranged copy…',
    act: { arrange: 'arrange', fill: 'fill' } as Record<string, string>,
    failed: (a: { ref: string; act: string }) => a.ref + ': could not ' + a.act + '.',
    startFailed: (a: { why: string }) => 'Could not start: ' + a.why,
    next: 'Next: ',
    detailsLabel: 'Technical details',
    detailsCopy: 'Copy',
    detailsCopied: 'Copied',
    err: {
      bad_number: ['Spacing must be a number, 0 mm or more.', 'Enter a value such as 2 and try again.'] as Cause,
      bad_step: ['The rotation step must be a number, 0° or more.', "Use a step such as 15, or 0 to keep each part's orientation, and try again."] as Cause,
      bad_res: ['The grid size must be a number above 0 mm.', 'Use a grid size such as 0.5 and try again.'] as Cause,
      bad_copies: (a: { max: number }): Cause => [
        'The number of copies must be a whole number from 1 to ' + num(a.max) + '.',
        'Enter a number of copies such as 10, or leave it empty to fill the plate, and try again.',
      ],
      bad_rotation: ['Choose a rotation mode that keeps the angle, aligns to the bed axes or allows any angle.', 'Choose one of the three options.'] as Cause,
      selection_changed: ['The selected project or plate changed.', 'Check the current selection and click again.'] as Cause,
      no_model: ['The project file has no 3D model.', 'Save the project again in OrcaSlicer and retry.'] as Cause,
      bad_unit: (a: { unit: string }): Cause => [
        'The project uses ' + a.unit + ' as its unit; only millimetres can be arranged.',
        'Convert the model to millimetres in OrcaSlicer, save it and retry.',
      ],
      no_build: ['The project file has no build section.', 'Save the project again in OrcaSlicer and retry.'] as Cause,
      bad_settings: (a: { whole?: boolean }): Cause => [
        a.whole ? 'The project file has a setting that is not a number.' : 'The project has an invalid setting.',
        'Save the project again in OrcaSlicer and retry.',
      ],
      build_layout: [
        "The project file's layout cannot be edited safely.",
        'Save the project again in OrcaSlicer (this rewrites the file) and retry.',
      ] as Cause,
      plate_missing: (a: { plate: number }): Cause => ['Plate ' + a.plate + " is not in the project's plate list.", 'Select an existing plate and retry.'],
      plate_gone: (a: { plate: number; plates: number }): Cause => [
        'Plate ' + a.plate + ' does not exist: the project has ' + a.plates + ' ' + one(a.plates, 'plate', 'plates') + '.',
        'Select one of the existing plates and retry.',
      ],
      plate_locked: (a: { plate: number }): Cause => ['Plate ' + a.plate + ' is locked in OrcaSlicer.', 'Unlock the plate in OrcaSlicer, then try again.'],
      plate_empty: (a: { plate: number }): Cause => ['Plate ' + a.plate + ' has no printable objects.', 'Select another plate, or add parts to this one.'],
      bed_small: (a: { res: number }): Cause => [
        'The bed is smaller than the ' + num(a.res) + ' mm grid used to place parts.',
        "Check the printer's bed shape in OrcaSlicer.",
      ],
      spacing_large: (a: { spacing: number; limit: number }): Cause => [
        'A spacing of ' + num(a.spacing) + ' mm leaves no room on this bed.',
        'Enter a spacing below ' + num(a.limit) + ' mm and try again.',
      ],
      bad_margin: (a: { max: number }): Cause => [
        'The bed edge margin must be a number from 0 to ' + num(a.max) + ' mm.',
        'Enter a margin such as 5, or 0 for none, and try again.',
      ],
      margin_large: (a: { margin: number; limit: number }): Cause => [
        'A bed edge margin of ' + num(a.margin) + ' mm leaves no room on this bed.',
        'Enter a margin below ' + num(a.limit) + ' mm, or a smaller spacing, and try again.',
      ],
      clearance_large: (a: { clearance: number; limit: number }): Cause => [
        "The plate prints by object, and the printer's extruder clearance radius of " + num(a.clearance) + ' mm leaves no room on this bed.',
        'Set the extruder clearance radius below ' + num(a.limit) + ' mm in the printer settings, or print layer by layer, and try again.',
      ],
      missing_requirements: (a: { names: string }): Cause => [
        'Arrange and Fill need ' + a.names + ', which could not be loaded.',
        'Reinstall the plugin from Orca Cloud, restart OrcaSlicer and try again.',
      ],
      unexpected: ['Something unexpected went wrong.', 'Try again. If it keeps happening, the details below help to diagnose it.'] as Cause,
    } as Record<string, Cause | ((a: never) => Cause)>,
    saveBusy: 'Another window is using the copies folder. Run Arrange or Fill again when it finishes.',
    saveFailed: (a: { ref: string }) => a.ref + ': could not save the arranged copy.\nNothing was opened; earlier copies are unchanged.',
    res: {
      placed: (a: { placed: number }) => 'Placed ' + num(a.placed) + ' ' + one(a.placed, 'object', 'objects') + '.',
      added: (a: { added: number; per: string }) =>
        'Filled the plate with ' + num(a.added) + ' extra ' + one(a.added, 'copy', 'copies') + (a.per ? ' (' + a.per + ').' : '.'),
      limit: (a: { max: number }) => 'Stopped at the ' + num(a.max) + '-copy limit.',
      tower: 'Kept an estimated prime tower area free, brim included. Its real size is only known after slicing: check it in Orca.',
      clearance: (a: { clearance: number }) =>
        'Print sequence is By object: kept ' + num(a.clearance) + ' mm XY clearance between parts. Orca still checks height and print order.',
      keep: 'Rotation was off: every part kept its orientation.',
      right: 'Parts kept their angle or aligned to the bed axes.',
      unplaced: (a: { names: string }) => 'Did not fit (moved above the plate): ' + a.names,
    },
    resWhat: {
      arrange: (a: { plate: number }) => 'Plate ' + a.plate + ' arranged',
      fill: (a: { plate: number }) => 'Plate ' + a.plate + ' filled',
    },
    checkTitle: 'Check before printing',
    open_: {
      asked: 'OrcaSlicer was asked to open this copy, in a new window unless single-instance mode is on.',
      dirty: 'If the copy did not open, save or discard your changes in OrcaSlicer, then open it by hand.',
      later: 'Finished while the panel was closed. The copy is not open yet.',
      failed: 'Could not open it automatically. Open the file by hand.',
      none: 'Could not find OrcaSlicer to open it. Open the file by hand.',
    } as Record<string, string>,
    copied: 'Path copied.',
    close: 'Close',
    savedTitle: 'Saved copies',
    savedRecovery: 'Recovery folder',
    savedBusy: 'Close other OrcaSlicer windows to check which copies can be moved.',
    savedUnavailable: 'Could not check saved copies. Check access to the plugin folder and try again.',
    savedChanged: 'The list of eligible copies changed. Review it and confirm again.',
    savedMeta: (a: { count: number; bytes: number }) => num(a.count) + ' ' + one(a.count, 'copy', 'copies') + ', ' + num(megabytes(a.bytes)) + ' MB',
    savedText: (a: { days: number }) =>
      'You can move copies older than ' + num(a.days) + ' ' + one(a.days, 'day', 'days') + ' to a recovery folder. The open project and the last successful copy stay here. Check for edits first.',
    savedRemove: (a: { old: number; days: number }) => 'Move copies older than ' + num(a.days) + ' ' + one(a.days, 'day', 'days') + ' (' + num(a.old) + ')',
    savedNone: (a: { days: number }) => 'No copies older than ' + num(a.days) + ' ' + one(a.days, 'day', 'days') + ' are eligible to move.',
    savedConfirmTitle: 'Move old copies?',
    savedConfirmText: (a: { old: number; bytes: number; days: number }) =>
      'Move ' + num(a.old) + ' ' + one(a.old, 'copy', 'copies') + ' older than ' + num(a.days) + ' ' + one(a.days, 'day', 'days') + ' (' + num(megabytes(a.bytes)) + ' MB) to a recovery folder in plugin storage? To free up disk space, delete the files there manually.',
    savedConfirm: 'Move',
    savedKeep: 'Keep them',
    savedRemoved: (a: { count: number; bytes: number }) => 'Moved ' + num(a.count) + ' ' + one(a.count, 'copy', 'copies') + ' (' + num(megabytes(a.bytes)) + ' MB).',
    savedFailed: (a: { failed: number }) => 'Could not move ' + num(a.failed) + ' ' + one(a.failed, 'copy', 'copies') + '. Close any open copies and try again.',
    savedNothing: 'Nothing was moved.',
    notifications: 'Notifications',
    copyFail: 'Copy failed. Path selected. Press Ctrl+C (⌘C on Mac).',
    req: 'Requirements',
    reqBlocked: (a: { names: string }) => 'Arrange and Fill are off: ' + a.names + ' could not be loaded. See Requirements below.',
    reqMissing: 'Not found',
    reqWhy: 'Needed to measure part outlines.',
    reqFix: 'OrcaSlicer installs it with the plugin. Reinstall the plugin from Orca Cloud so OrcaSlicer installs its packages again, then restart OrcaSlicer.',
    reqCheck: 'Check again',
    reqChecking: 'Checking…',
  };
}

export type Strings = ReturnType<typeof en>;

function ptBR(num: Num): Strings {
  return {
    title: 'Organizer',
    sub: 'Shape-Aware Arrange: encaixa e preenche a placa pelo contorno de cada peça.',
    spacingLabel: 'Espaçamento entre peças',
    spacingHelp:
      'Folga mantida entre o contorno de cada peça visto de cima, a borda da mesa e as áreas excluídas. Se a placa imprime um objeto por vez, a folga da extrusora do Orca pode aumentá-la; o resultado avisa.',
    goHelp: 'Encaixa os objetos da placa e não adiciona nada. O resultado é um arquivo novo; o seu projeto não é alterado.',
    fillHelp: 'Arruma os originais e adiciona em rodízio até 300 cópias das peças que couberam. As peças que não couberam aparecem em uma lista separada.',
    busyHint: 'Uma execução está em andamento. Aguarde o fim, ou cancele, para alterar estes campos.',
    adv: 'Avançado',
    advMeta: 'rotação, cópias, margem da borda',
    help: 'Como funciona',
    result: 'Resultado',
    nothingYet: 'Nada arrumado ainda',
    nothingYetText: 'Arrumar encaixa os objetos da placa pelo contorno real. Preencher depois adiciona cópias até não caber mais nada. O resultado é um arquivo novo; o seu projeto não é alterado.',
    again: 'Nova arrumação',
    statusOffline: 'Sem resposta',
    statusProblem: 'Sem projeto',
    statusReading: 'Lendo…',
    rotationLabel: 'Rotação',
    optAuto: 'Qualquer ângulo',
    optRight: 'Manter o ângulo ou alinhar aos eixos da mesa',
    copiesLabel: 'Máximo de cópias ao preencher',
    copiesHelp: 'O preenchimento para depois deste número de cópias, ou antes, se a placa encher. Deixe vazio para preencher a placa (até 300).',
    copiesEmpty: 'Até encher',
    marginErr: 'Digite de 0 a 50 mm com no máximo uma casa decimal.',
    marginLabel: 'Margem da borda da mesa',
    marginHelp: 'Espaço extra mantido livre ao longo de cada borda da mesa, além do espaçamento, para caber um skirt ou brim. 0 mm mantém o arranjo usual (até 50 mm).',
    optKeep: 'Não girar',
    rotationHelp: 'Qualquer ângulo testa orientações de 1° em 1°. O alinhamento aos eixos mantém o ângulo atual ou usa 0°, 90°, 180° ou 270° em relação à mesa. Não girar mantém o ângulo atual.',
    cancel: 'Cancelar',
    cancelPending: 'Cancelando…',
    open: 'Abrir no OrcaSlicer',
    openAgain: 'Abrir de novo',
    copy: 'Copiar caminho',
    retry: 'Tentar novamente',
    retrying: 'Tentando…',
    foot: 'Brim, suportes e skirt não entram na conta. Confira a placa antes de imprimir.',
    barLabel: 'Progresso',
    loadingLabel: 'Carregando o projeto',
    go: (a) => 'Arrumar placa ' + a.plate,
    fill: (a) => 'Preencher placa ' + a.plate,
    goNone: 'Arrumar placa atual',
    fillNone: 'Preencher placa atual',
    untitled: 'sem título',
    untitledProject: 'Projeto sem título',
    ref: (a) => a.name + ', placa ' + a.plate,
    sep: ': ',
    list: ', ',
    ctx: (a) =>
      a.name + ' · placa ' + a.plate + ' selecionada' + (a.objects == null ? '' : ' · ' + num(a.objects) + ' ' + one(a.objects, 'objeto', 'objetos') + ' no projeto'),
    ctxProblem: 'Não foi possível ler o projeto. Abra um projeto no OrcaSlicer e tente novamente.',
    reading: 'Lendo o projeto…',
    emptyProject: 'Nenhum objeto encontrado no projeto. Adicione peças a uma placa primeiro.',
    starting: 'Iniciando…',
    spacingErr: 'Informe um espaçamento de 0 mm ou mais.',
    spacingPasteErr: 'Cole um número em milímetros com até três casas decimais. A única unidade opcional é mm.',
    stale: (a) => 'A execução abaixo é de ' + a.ref + ', não da seleção atual.',
    offline: 'O Organizer não está respondendo.',
    offlineHelp: 'Confira se ele está ativado em Plugins no OrcaSlicer. Tentando de novo automaticamente.',
    bridgeMissing: 'Aguardando a conexão com o OrcaSlicer. Abra o Organizer no OrcaSlicer. O painel vai se reconectar automaticamente.',
    launchMissing: 'O plugin não confirmou o início. Confira as cópias salvas antes de iniciar de novo.',
    checkRun: 'Verificar andamento',
    phase: {
      read: 'Lendo o projeto…',
      footprint: 'Medindo o contorno das peças',
      place: 'Posicionando as peças',
      patterns: 'Testando padrões repetidos',
      fill: 'Adicionando cópias',
    },
    plateLabel: (a) => 'Placa ' + a.plate,
    countShort: (a) => num(a.i + 1) + ' de ' + num(a.n),
    count: (a) =>
      a.n != null
        ? num(a.i + 1) + ' de ' + num(a.n) + (a.subject ? ' · ' + a.subject : '')
        : num(a.count ?? 0) + ' ' + one(a.count ?? 0, 'cópia adicionada', 'cópias adicionadas'),
    cancelling: (a) => a.ref + ': cancelando…',
    cancelled: (a) => a.ref + ': cancelado. Nenhuma cópia arrumada foi salva ou aberta.',
    cancelRemaining: (a) => a.ref + ': cancelado. Ainda há um arquivo temporário em',
    retryCleanup: 'Tentar remover o arquivo de novo',
    saving: (a) => a.ref + ': salvando a cópia arrumada…',
    act: { arrange: 'arrumar', fill: 'preencher' },
    failed: (a) => a.ref + ': não foi possível ' + a.act + '.',
    startFailed: (a) => 'Não foi possível iniciar: ' + a.why,
    next: 'Próximo passo: ',
    detailsLabel: 'Detalhes técnicos',
    detailsCopy: 'Copiar',
    detailsCopied: 'Copiado',
    err: {
      bad_number: ['O espaçamento deve ser um número de 0 mm ou mais.', 'Digite um valor como 2 e tente novamente.'],
      bad_step: ['O passo de rotação deve ser um número de 0° ou mais.', 'Use um passo como 15, ou 0 para manter a orientação de cada peça, e tente novamente.'],
      bad_res: ['O tamanho da grade deve ser um número acima de 0 mm.', 'Use um tamanho de grade como 0,5 e tente novamente.'],
      bad_copies: (a: { max: number }): Cause => [
        'O número de cópias deve ser um número inteiro de 1 a ' + num(a.max) + '.',
        'Digite um número de cópias como 10, ou deixe vazio para preencher a placa, e tente novamente.',
      ],
      bad_rotation: ['A rotação pode manter o ângulo, alinhar aos eixos da mesa ou permitir qualquer ângulo.', 'Escolha uma das três opções.'],
      selection_changed: ['O projeto ou a placa selecionada mudou.', 'Confira a seleção atual e clique de novo.'],
      no_model: ['O arquivo do projeto não tem modelo 3D.', 'Salve o projeto de novo no OrcaSlicer e tente novamente.'],
      bad_unit: (a: { unit: string }): Cause => [
        'O projeto usa ' + a.unit + ' como unidade; só é possível arrumar em milímetros.',
        'Converta o modelo para milímetros no OrcaSlicer, salve e tente novamente.',
      ],
      no_build: ['O arquivo do projeto não tem a seção de montagem (build).', 'Salve o projeto de novo no OrcaSlicer e tente novamente.'],
      bad_settings: (a: { whole?: boolean }): Cause => [
        a.whole ? 'O arquivo do projeto tem uma configuração que não é um número.' : 'O projeto tem uma configuração inválida.',
        'Salve o projeto de novo no OrcaSlicer e tente novamente.',
      ],
      build_layout: [
        'A estrutura do arquivo do projeto não pode ser editada com segurança.',
        'Salve o projeto de novo no OrcaSlicer (isso reescreve o arquivo) e tente novamente.',
      ],
      plate_missing: (a: { plate: number }): Cause => ['A placa ' + a.plate + ' não está na lista de placas do projeto.', 'Selecione uma placa existente e tente novamente.'],
      plate_gone: (a: { plate: number; plates: number }): Cause => [
        'A placa ' + a.plate + ' não existe: o projeto tem ' + a.plates + ' ' + one(a.plates, 'placa', 'placas') + '.',
        'Selecione uma das placas existentes e tente novamente.',
      ],
      plate_locked: (a: { plate: number }): Cause => ['A placa ' + a.plate + ' está travada no OrcaSlicer.', 'Destrave a placa no OrcaSlicer e tente novamente.'],
      plate_empty: (a: { plate: number }): Cause => ['A placa ' + a.plate + ' não tem objetos imprimíveis.', 'Selecione outra placa ou adicione peças a esta.'],
      bed_small: (a: { res: number }): Cause => [
        'A mesa é menor que a grade de ' + num(a.res) + ' mm usada para posicionar as peças.',
        'Confira o formato da mesa da impressora no OrcaSlicer.',
      ],
      spacing_large: (a: { spacing: number; limit: number }): Cause => [
        'Um espaçamento de ' + num(a.spacing) + ' mm não deixa espaço nesta mesa.',
        'Digite um espaçamento menor que ' + num(a.limit) + ' mm e tente novamente.',
      ],
      bad_margin: (a: { max: number }): Cause => [
        'A margem da borda da mesa deve ser um número de 0 a ' + num(a.max) + ' mm.',
        'Digite uma margem como 5, ou 0 para nenhuma, e tente novamente.',
      ],
      margin_large: (a: { margin: number; limit: number }): Cause => [
        'Uma margem da borda de ' + num(a.margin) + ' mm não deixa espaço nesta mesa.',
        'Digite uma margem menor que ' + num(a.limit) + ' mm, ou um espaçamento menor, e tente novamente.',
      ],
      clearance_large: (a: { clearance: number; limit: number }): Cause => [
        'A placa imprime um objeto por vez, e o raio de folga da extrusora da impressora, de ' + num(a.clearance) + ' mm, não deixa espaço nesta mesa.',
        'Defina o raio de folga da extrusora abaixo de ' + num(a.limit) + ' mm nas configurações da impressora, ou imprima camada por camada, e tente novamente.',
      ],
      missing_requirements: (a: { names: string }): Cause => [
        'Arrumar e Preencher precisam de ' + a.names + ', que não puderam ser carregados.',
        'Reinstale o plugin pelo Orca Cloud, reinicie o OrcaSlicer e tente novamente.',
      ],
      unexpected: ['Algo inesperado deu errado.', 'Tente novamente. Se continuar, o detalhe técnico abaixo ajuda a diagnosticar.'],
    },
    saveBusy: 'Outra janela está usando a pasta de cópias. Quando ela terminar, use Arrumar ou Preencher de novo.',
    saveFailed: (a) => a.ref + ': não foi possível salvar a cópia arrumada.\nNada foi aberto; as cópias anteriores continuam intactas.',
    res: {
      placed: (a) => num(a.placed) + ' ' + one(a.placed, 'objeto posicionado', 'objetos posicionados') + '.',
      added: (a) => 'Placa preenchida com ' + num(a.added) + ' ' + one(a.added, 'cópia extra', 'cópias extras') + (a.per ? ' (' + a.per + ').' : '.'),
      limit: (a) => 'Parou no limite de ' + num(a.max) + ' ' + one(a.max, 'cópia', 'cópias') + '.',
      tower: 'Área estimada da torre de limpeza (prime tower) mantida livre, brim incluído. O tamanho real só é conhecido depois do fatiamento: confira no Orca.',
      clearance: (a) =>
        'A sequência de impressão é Por objeto: mantida folga XY de ' + num(a.clearance) + ' mm entre as peças. O Orca ainda confere altura e ordem de impressão.',
      keep: 'Rotação desligada: cada peça manteve a orientação.',
      right: 'As peças mantiveram o ângulo ou foram alinhadas aos eixos da mesa.',
      unplaced: (a) => 'Não couberam (movidas para fora da placa): ' + a.names,
    },
    resWhat: {
      arrange: (a: { plate: number }) => 'Placa ' + a.plate + ' arrumada',
      fill: (a: { plate: number }) => 'Placa ' + a.plate + ' preenchida',
    },
    checkTitle: 'Confira antes de imprimir',
    open_: {
      asked: 'O OrcaSlicer recebeu o pedido para abrir esta cópia em uma nova janela, a menos que o modo de instância única esteja ativado.',
      dirty: 'Se a cópia não abriu, salve ou descarte as suas alterações no OrcaSlicer e depois abra-a manualmente.',
      later: 'Concluído com o painel fechado. A cópia ainda não foi aberta.',
      failed: 'Não foi possível abrir automaticamente. Abra o arquivo manualmente.',
      none: 'Não foi possível encontrar o OrcaSlicer para abrir a cópia. Abra o arquivo manualmente.',
    },
    copied: 'Caminho copiado.',
    close: 'Fechar',
    savedTitle: 'Cópias salvas',
    savedRecovery: 'Pasta de recuperação',
    savedBusy: 'Feche as outras janelas do OrcaSlicer para verificar quais cópias podem ser movidas.',
    savedUnavailable: 'Não foi possível verificar as cópias salvas. Confira o acesso à pasta do plugin e tente de novo.',
    savedChanged: 'A lista de cópias disponíveis mudou. Confira a lista e confirme de novo.',
    savedMeta: (a) => num(a.count) + ' ' + one(a.count, 'cópia', 'cópias') + ', ' + num(megabytes(a.bytes)) + ' MB',
    savedText: (a) =>
      'É possível mover cópias com mais de ' + num(a.days) + ' ' + one(a.days, 'dia', 'dias') + ' para uma pasta de recuperação. O projeto aberto e a última cópia criada com sucesso ficam aqui. Confira se houve edições.',
    savedRemove: (a) => 'Mover cópias com mais de ' + num(a.days) + ' ' + one(a.days, 'dia', 'dias') + ' (' + num(a.old) + ')',
    savedNone: (a) => 'Não há cópias com mais de ' + num(a.days) + ' ' + one(a.days, 'dia', 'dias') + ' disponíveis para mover.',
    savedConfirmTitle: 'Mover cópias antigas?',
    savedConfirmText: (a) =>
      'Mover ' + num(a.old) + ' ' + one(a.old, 'cópia', 'cópias') + ' com mais de ' + num(a.days) + ' ' + one(a.days, 'dia', 'dias') + ' (' + num(megabytes(a.bytes)) + ' MB) para uma pasta de recuperação no armazenamento do plugin? Para liberar espaço, exclua os arquivos dessa pasta manualmente.',
    savedConfirm: 'Mover',
    savedKeep: 'Manter',
    savedRemoved: (a) => num(a.count) + ' ' + one(a.count, 'cópia movida', 'cópias movidas') + ' (' + num(megabytes(a.bytes)) + ' MB).',
    savedFailed: (a) => 'Não foi possível mover ' + num(a.failed) + ' ' + one(a.failed, 'cópia', 'cópias') + '. Feche as cópias abertas e tente de novo.',
    savedNothing: 'Nada foi movido.',
    notifications: 'Notificações',
    copyFail: 'Falha ao copiar. Caminho selecionado. Use Ctrl+C. No Mac, ⌘C.',
    req: 'Requisitos',
    reqBlocked: (a: { names: string }) => 'Arrumar e Preencher estão desativados: ' + a.names + ' não puderam ser carregados. Veja Requisitos abaixo.',
    reqMissing: 'Não encontrado',
    reqWhy: 'Necessário para medir o contorno das peças.',
    reqFix: 'O OrcaSlicer instala junto com o plugin. Reinstale o plugin pelo Orca Cloud para o OrcaSlicer instalar os pacotes de novo e reinicie o OrcaSlicer.',
    reqCheck: 'Verificar de novo',
    reqChecking: 'Verificando…',
  };
}

const BY_PRIMARY = new Map<string, Lang>([['pt', 'pt-BR'], ['es', 'es'], ['de', 'de'], ['zh', 'zh-CN'], ['pl', 'pl'], ['ru', 'ru']]);
/**
 * The supported language of a host (`pt_BR`, `es`, `zh_CN`) or browser (`pt-BR`, `es-MX`, `zh-Hans-CN`) language, by its
 * primary part: any Portuguese is pt-BR and any Chinese, Traditional included, is Simplified. Everything else is English.
 */
export const pickLang = (language: string | null | undefined): Lang => BY_PRIMARY.get((language || '').toLowerCase().split(/[-_]/)[0]) ?? 'en';

const LOCALES: Record<Lang, string> = { en: 'en-US', 'pt-BR': 'pt-BR', es: 'es', de: 'de', 'zh-CN': 'zh-CN', pl: 'pl-PL', ru: 'ru-RU' };
/**
 * The locale numbers are written in. Spanish and German are written differently by country (2,5 in Spain and Argentina,
 * 2.5 in Mexico; 1.234,5 in Germany, 1’234.5 in Switzerland), so a system region of the same language is used.
 */
export function localeOf(lang: Lang): string {
  if (lang === 'es' || lang === 'de') {
    const system = typeof navigator !== 'undefined' ? navigator.languages ?? [] : [];
    const regional = system.find((l) => l.toLowerCase().startsWith(lang + '-'));
    if (regional && Intl.NumberFormat.supportedLocalesOf(regional).length) return regional;
  }
  return LOCALES[lang];
}

const formatters = new Map<Lang, Intl.NumberFormat>();
export function numberFormat(lang: Lang): Num {
  let nf = formatters.get(lang);
  if (!nf) {
    nf = new Intl.NumberFormat(localeOf(lang), { maximumFractionDigits: 2 });
    formatters.set(lang, nf);
  }
  const format = nf;
  return (n) => format.format(n);
}

/**
 * CLDR plural rules (Intl): `one` only where the language says so. Chinese has no plural and needs none of this; Polish
 * and Russian have three integer forms and use their own rule (`plPlural`, `ruPlural` in messages.pl.ts, messages.ru.ts).
 */
function pluralOf(lang: Lang): Plural {
  const rules = new Intl.PluralRules(LOCALES[lang]);
  return (n, singular, other) => (rules.select(n) === 'one' ? singular : other);
}

const TABLES: Record<Lang, (num: Num, plural: Plural) => Strings> = { en, 'pt-BR': ptBR, es, de, 'zh-CN': zhCN, pl, ru };
const tables = new Map<Lang, Strings>();
export function strings(lang: Lang): Strings {
  let t = tables.get(lang);
  if (!t) {
    t = TABLES[lang](numberFormat(lang), pluralOf(lang));
    tables.set(lang, t);
  }
  return t;
}

/** English table, for the "is this cause known" test and the parity checks. */
export const ENGLISH: Strings = strings('en');
