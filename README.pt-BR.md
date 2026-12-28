<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/orca_organizer-hero-dark-pt-BR.png">
    <img alt="Organizer: organize as peças pelo contorno real e encha a mesa com mais cópias" src="assets/readme/orca_organizer-hero-light-pt-BR.png" width="100%">
  </picture>
</p>

<h1 align="center">🧩 Organizer</h1>
<p align="center"><b>Organize as peças pelo contorno real e encha a mesa com mais cópias.</b><br><sub>Um plugin para o OrcaSlicer · by bloodf</sub></p>

<p align="center">
  <a href="https://cloud.orcaslicer.com/p/5bf381fd42d4"><img alt="Instalar pelo Orca Cloud" src="https://img.shields.io/badge/Orca_Cloud-Instalar-00628c?style=for-the-badge"></a>
  <a href="https://github.com/bloodf/orca_organizer/releases/latest"><img alt="Última versão" src="https://img.shields.io/github/v/release/bloodf/orca_organizer?style=for-the-badge&color=00628c&label=vers%C3%A3o"></a>
  <img alt="OrcaSlicer 2.5+" src="https://img.shields.io/badge/OrcaSlicer-2.5%2B-555?style=for-the-badge">
  <a href="LICENSE"><img alt="Licença" src="https://img.shields.io/github/license/bloodf/orca_organizer?style=for-the-badge&color=555&label=licen%C3%A7a"></a>
</p>

<p align="center">
  <a href="#-instalação">Instalar</a> · <a href="#-recursos">Recursos</a> · <a href="#-como-usar">Como usar</a> · <a href="#-perguntas-frequentes">Perguntas frequentes</a> · <a href="README.md">English</a>
</p>

## ✨ O que faz

O Organizar do próprio OrcaSlicer trata cada objeto como o seu fecho convexo, então peças côncavas como flocos de neve, estrelas, pentes e letras ficam espaçadas como se fossem discos ou caixas. O Organizer arruma a mesa pelo contorno real de cada objeto visto de cima, então braços e dentes se encaixam e cabem mais peças. **Preencher** adiciona cópias das peças que couberam. O Organizer salva o resultado em um arquivo de projeto novo e pede ao OrcaSlicer que o abra. O arquivo original permanece intacto.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/orca_organizer-screen-result-dark-pt-BR.png">
    <img alt="A aba Organizer depois de preencher: 14 objetos posicionados, 23 cópias extras e o resultado com Abrir de novo e Copiar caminho" src="assets/readme/orca_organizer-screen-result-light-pt-BR.png" width="100%">
  </picture>
</p>

## 📦 Instalação

Primeiro, encontre a janela **Plugins** do OrcaSlicer:

- **Windows e Linux:** clique na setinha ▾ à direita de **File**, no canto superior esquerdo da janela do OrcaSlicer, e depois em **Plugins**. (Aqui o **Plugins** não fica dentro do **File**.)
- **macOS:** clique em **File** na barra de menus no alto da tela (ao lado de **OrcaSlicer**) e depois em **Plugins**.

Pelo Orca Cloud: entre no Orca Cloud pelo OrcaSlicer, abra **Plugins** e clique em **Install plugin**. A lista de plugins do Orca Cloud abre no navegador: encontre o *Shape-Aware Arrange* e assine, ou vá direto à [página do plugin](https://cloud.orcaslicer.com/p/5bf381fd42d4). As atualizações chegam sozinhas.

A partir de um arquivo:

1. Baixe `shape_arrange_any.py` da [última versão](https://github.com/bloodf/orca_organizer/releases/latest).
2. Abra **Plugins** como acima.
3. Clique na setinha na ponta esquerda do botão **Install plugin** e escolha **Install local plugin**. O botão passa a dizer **Install local plugin**: clique nele e selecione o arquivo.
4. Marque **Activate** e aceite o pedido de permissão para threads. A arrumação roda em segundo plano, e o OrcaSlicer continua respondendo.

Os nomes de menu acima são os do OrcaSlicer em inglês.

| Requisito | Versão |
|---|---|
| OrcaSlicer | 2.5 ou mais novo (o primeiro com plugins em Python) |
| WebView do sistema | macOS 14.5 ou mais novo (WebKit 17.5), Windows WebView2, Linux WebKitGTK 2.44 ou mais novo |
| Pacotes Python | `numpy` 2.x e `pillow` 11 a 13, instalados pelo OrcaSlicer na primeira instalação |
| Projeto | 3MF em milímetros |

## 🧰 Recursos

<table>
  <tr>
    <td width="50%" valign="top">
      <img alt="Aproxime peças pelo formato: o painel medindo o contorno das peças, 9 de 14" src="assets/orca-cloud/orca_organizer-feature-01-shape-pt-BR.png" width="100%">
      <p><b>Aproxime peças pelo formato</b><br>Cada peça é posicionada pelo contorno real visto de cima e testada nas 360 rotações, em passos de 1°.</p>
    </td>
    <td width="50%" valign="top">
      <img alt="Preencha a mesa com cópias: o painel adicionando cópias, 17 até agora" src="assets/orca-cloud/orca_organizer-feature-02-fill-pt-BR.png" width="100%">
      <p><b>Preencha a mesa com cópias</b><br>Preencher alterna entre os originais que couberam e adiciona cópias até encher a mesa ou atingir o limite escolhido.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img alt="Ajuste distância e rotação: a seção Avançado com as três opções de rotação e o máximo de cópias" src="assets/orca-cloud/orca_organizer-feature-03-spacing-pt-BR.png" width="100%">
      <p><b>Ajuste distância e rotação</b><br>Defina a folga em milímetros e escolha qualquer ângulo, alinhamento aos eixos da mesa ou nenhuma rotação.</p>
    </td>
    <td width="50%" valign="top">
      <img alt="Revise a mesa organizada: o resultado com 14 objetos posicionados e a cópia salva" src="assets/orca-cloud/orca_organizer-feature-04-review-pt-BR.png" width="100%">
      <p><b>Revise a mesa organizada</b><br>O Organizer salva um projeto separado. O painel mostra o que foi posicionado e o que não coube.</p>
    </td>
  </tr>
</table>

| | Recurso | O que você ganha |
|---|---|---|
| | Balanços | Cada contorno é o modelo 3D inteiro projetado para baixo, então nada é colocado embaixo do balanço de outra peça. |
| | Borda da mesa e áreas excluídas | O espaçamento também vale para a borda da mesa e para as áreas excluídas da impressora. |
| | Margem da borda da mesa | *Margem da borda da mesa*, em **Avançado**, deixa uma faixa extra livre ao longo de cada borda da mesa, além do espaçamento, para caber um skirt ou brim (0 a 50 mm, 0 por padrão). O espaçamento continua sendo a folga entre as peças. |
| | Torre de limpeza | Em mesas multicoloridas com a torre ativada e a posição salva, o Organizer reserva a área estimada da torre, incluindo o brim. |
| | Impressão por objeto | As peças ficam afastadas pelo menos o raio de folga da extrusora e são arrumadas como fechos convexos, porque é isso que o Orca confere. |
| | Padrões repetidos | Para cópias da mesma peça, o plugin mede o quanto duas cópias se encaixam, cobre a mesa com esse padrão e encaixa o resto nos vãos. |
| | Nova tentativa mais fina | Se sobrarem peças, a mesa é tentada mais uma vez em uma grade de 0,25 mm, que deixa formas justas se encaixarem. |
| | Quantidade do pedido | *Máximo de cópias ao preencher* limita as cópias adicionais. Para obter 12 peças iguais contando a original, informe 11. Deixe em branco para adicionar até 300 cópias. |
| | Ajustes lembrados | O espaçamento, a rotação, o máximo de cópias e a margem da borda da última execução iniciada voltam depois de reiniciar o OrcaSlicer. |
| | Progresso e Cancelar | A execução mostra a fase e a contagem. **Cancelar** interrompe a execução no próximo ponto de verificação. Uma execução cancelada não salva nem abre uma cópia arrumada. Se sobrar um arquivo temporário, o painel mostra o caminho e um botão para tentar removê-lo de novo. |
| | O resto não muda | Cores, pintura, modificadores, ajustes por objeto e as outras mesas ficam como estão. |
| | Linha de comando | O núcleo de encaixe também roda em arquivos 3MF fora do OrcaSlicer. Veja [como funciona](docs/how-it-works.md#command-line) (em inglês). |

<a id="-como-usar"></a>
## 🛠️ Como usar

1. Selecione no OrcaSlicer a mesa que você quer arrumar.
2. Clique na aba **Organizer** da janela principal. Ela mostra o projeto e a mesa selecionada, e acompanha a sua seleção.
3. Ajuste o **Espaçamento entre peças** e clique em **Arrumar placa N**. Para também adicionar cópias, clique em **Preencher placa N**. Ao colar um valor, use até três casas decimais e, se quiser, a unidade `mm`. Se a placa ou o projeto mudar, confira a seleção atualizada e clique de novo.
4. Aceite o pedido de permissão para abrir programas na primeira vez que quiser abrir uma cópia arrumada.
5. Confira no resultado quantas peças foram posicionadas e quais ficaram em uma fileira acima da mesa. **Abrir no OrcaSlicer** pede ao programa que abra a cópia. **Copiar caminho** copia a localização completa do arquivo.
6. Fatie e confira a mesa no OrcaSlicer antes de imprimir.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/orca_organizer-screen-advanced-dark-pt-BR.png">
    <img alt="A aba Organizer com Avançado aberto: opções de rotação e limite de cópias adicionais" src="assets/readme/orca_organizer-screen-advanced-light-pt-BR.png" width="100%">
  </picture>
</p>

Em **Avançado**, *Manter o ângulo ou alinhar aos eixos da mesa* permite conservar o ângulo atual da peça ou girá-la para 0°, 90°, 180° ou 270° em relação à mesa. Por exemplo, uma peça a 30° pode passar para 90°. *Não girar* mantém o ângulo atual. *Qualquer ângulo* testa mais orientações e pode acomodar mais peças.

Se o plugin não confirmar o início, clique em **Verificar andamento** e confira as **Cópias salvas** antes de iniciar de novo. O painel nunca repete a ação automaticamente.

Onde o OrcaSlicer não tem abas de plugin, clique em **Run** no *Shape-Aware Arrange* na janela **Plugins** (veja [Instalação](#-instalação)). Ele abre os mesmos controles em um painel encaixado à direita, e as duas entradas compartilham uma só execução.

O Organizer usa o espaçamento solicitado como folga mínima entre os contornos das peças posicionadas, vistos de cima. Peças fixas que avançam sobre a mesa selecionada também ocupam espaço. As posições ficam em uma grade de 0,5 mm, então a folga real costuma ser cerca de 1 mm maior, até cerca de 2 mm em bordas inclinadas. Os detalhes de cada etapa estão em [como funciona](docs/how-it-works.md) (em inglês).

## 🔒 Privacidade e segurança

O Organizer trabalha no seu computador e não faz nenhuma conexão de rede. O painel é uma página offline embutida no arquivo do plugin, e os testes a carregam sob uma política de segurança de conteúdo que não permite conexões. O próprio OrcaSlicer baixa `numpy` e `pillow` quando o plugin é instalado pela primeira vez.

O OrcaSlicer exporta uma cópia do projeto aberto, inclusive as alterações não salvas. O Organizer grava na pasta de armazenamento do plugin. Ali ficam as cópias arrumadas (`<projeto>-arranged-<data>-<hora>-<id>.3mf`), o `settings.json`, o `organizer-icon.png`, os arquivos de bloqueio, os marcadores da última cópia, as pastas de recuperação e os arquivos temporários. Ao concluir ou cancelar a execução, o Organizer tenta remover de `jobs/<id>/` a cópia exportada. Em caso de falha, ela fica disponível para diagnóstico. O plugin mantém até 10 pastas de execuções recentes e remove as inativas com mais de 30 dias.

O plugin preserva o projeto original e as cópias arrumadas anteriores. Ele pede permissão para usar threads em segundo plano e para solicitar ao OrcaSlicer que abra a nova cópia.

O contorno é só a geometria do modelo. Brim, suportes, skirt e movimentos de deslocamento não entram na conta, e a torre de limpeza é uma estimativa. O resultado é uma arrumação, não uma verificação de impressão.

## ❓ Perguntas frequentes

<details>
<summary>Por que ele abre uma cópia em vez de mover as peças no meu projeto?</summary>

O Organizer exporta uma cópia do projeto, atualiza as posições nessa cópia e registra as peças extras adicionadas por Preencher. Não há alterações a desfazer no projeto original. Para voltar, retome o projeto de origem ou abra uma cópia anterior.
</details>

<details>
<summary>A folga entre as peças ficou maior do que o espaçamento que eu defini.</summary>

O espaçamento é um mínimo. As peças ficam em uma grade de 0,5 mm, então a folga real costuma ser cerca de 1 mm maior, até cerca de 2 mm em bordas inclinadas. Quando a mesa imprime um objeto por vez, o raio de folga da extrusora substitui um espaçamento menor, e o resultado avisa.
</details>

<details>
<summary>Algumas peças não couberam. Onde elas estão?</summary>

Elas vão para uma fileira acima da mesa e aparecem na lista do resultado. Diminua o espaçamento, permita a rotação automática ou passe algumas peças para outra mesa.
</details>

<details>
<summary>As peças se sobrepuseram quando um objeto tinha várias instâncias.</summary>

Era um defeito das versões anteriores à 0.9.5. As peças da mesa eram lidas de uma lista que o OrcaSlicer salva no projeto e que fica desatualizada quando instâncias são adicionadas ou removidas. Desde a 0.9.5 o plugin pega toda peça cuja posição está na mesa selecionada. Atualize para a versão mais nova.
</details>

<details>
<summary>O OrcaSlicer travou ao abrir depois que instalei o plugin.</summary>

As versões 0.9.0 a 0.9.2 derrubavam o OrcaSlicer ao abrir. Isso foi corrigido na 0.9.3. Se aparecer "Could not start: plugin.storage() must be called from a plugin callback", atualize também: esse foi corrigido na 0.9.4.
</details>

<details>
<summary>Não vejo a aba Organizer.</summary>

A aba precisa de um OrcaSlicer com páginas de plugin, e o número de abas visíveis é definido em <b>Preferences > General > Plugins > Visible plugin pages</b>. Sem a aba, clique em <b>Run</b> no <i>Shape-Aware Arrange</i> na janela <b>Plugins</b>.
</details>

<details>
<summary>Onde ficam as cópias arrumadas, e posso apagá-las?</summary>

As cópias ficam na pasta de armazenamento do plugin. <b>Copiar caminho</b> copia o caminho completo. O resultado mostra o caminho se não for possível abrir o arquivo ou copiar o caminho.

<b>Cópias salvas</b> informa quantas cópias arrumadas há na pasta e o tamanho delas. Confira as alterações e feche as outras janelas do OrcaSlicer antes de usar <b>Mover cópias com mais de 7 dias</b>. O projeto aberto e a última cópia criada com sucesso ficam no lugar. Se a seleção ou os arquivos disponíveis mudarem, confira a lista e confirme de novo.

Após a operação, o painel mostra a pasta de recuperação (`removed-<id>`). É possível abrir uma cópia nessa pasta ou movê-la de volta. Para liberar espaço, confira os arquivos e exclua manualmente os que não quiser mais guardar. O Organizer não consegue detectar todos os arquivos abertos em outros programas. Veja os detalhes em [Saved copies](docs/how-it-works.md#saved-copies) (em inglês).
</details>

<details>
<summary>Quanto tempo leva uma execução?</summary>

Depende das peças, dos ângulos a testar e do computador. Uma mesa cheia pode exigir outra tentativa com uma grade mais fina. A janela pode pausar brevemente durante a exportação. Depois, o cálculo roda em segundo plano e o painel mostra o progresso.
</details>

<details>
<summary>Ele considera brim, suportes e a torre de limpeza?</summary>

Brim, suportes e skirt não entram no contorno das peças. A estimativa da torre de limpeza inclui o brim da própria torre. Sem coordenadas para a torre, o Organizer não reserva espaço para ela. Se faltar apenas uma coordenada, a execução para. Confira a mesa e a profundidade real da torre no OrcaSlicer depois de fatiar.
</details>

<details>
<summary>A cópia arrumada abriu em uma segunda janela do OrcaSlicer.</summary>

O Organizer pede ao sistema operacional que abra um arquivo separado. O OrcaSlicer decide em qual janela abri-lo. Confira a opção de instância única em Preferências. Se a cópia não aparecer, verifique se há alterações não salvas e use o caminho do arquivo para abri-lo manualmente.
</details>

<details>
<summary>As peças podem ser espelhadas ou inclinadas para caber melhor?</summary>

Não. As peças mantêm a altura e ficam na mesa. Elas só se movem em X e Y e giram em torno do eixo vertical. A lista completa de limites está em <a href="docs/how-it-works.md#known-limits">como funciona</a> (em inglês).
</details>

## 🌍 Idiomas

Inglês, português do Brasil, espanhol, alemão, chinês simplificado, polonês e russo. O painel segue o idioma do OrcaSlicer e mostra inglês em qualquer outro.

## 🧩 Mais plugins do bloodf

| | Plugin | O que faz | |
|:-:|---|---|---|
| <img alt="Ícone do Organizer" src="assets/orca-cloud/orca_organizer-tile.png" width="40"> | 🧩 **Organizer** · você está aqui | Organize as peças pelo contorno real e encha a mesa com mais cópias. | |
| <img alt="Ícone do Embedder" src="https://raw.githubusercontent.com/bloodf/embedder/main/assets/orca-cloud/embedder-tile.png" width="40"> | 🧲 [Embedder](https://github.com/bloodf/embedder) | Bolsos para ímãs e NFC, com a pausa na camada certa. | [Instalar](https://cloud.orcaslicer.com/p/58222d4f9e52) |
| <img alt="Ícone do Print Calculator" src="https://raw.githubusercontent.com/bloodf/orca_print_calculator/main/assets/orca-cloud/orca_print_calculator-tile.png" width="40"> | 💰 [Print Calculator](https://github.com/bloodf/orca_print_calculator) | Preço de cada mesa: filamento, energia, mão de obra, taxas e margem. | [Instalar](https://cloud.orcaslicer.com/p/521c07cf6de2) |
| <img alt="Ícone do Spooler" src="https://raw.githubusercontent.com/bloodf/spooler/main/assets/orca-cloud/spooler-tile.png" width="40"> | 🧵 [Spooler](https://github.com/bloodf/spooler) | Seu estoque do Spoolman dentro do OrcaSlicer, com o que resta em cada bobina. | [Instalar](https://cloud.orcaslicer.com/p/50c35dcbd6f3) |
| <img alt="Ícone do Kobra Control" src="https://raw.githubusercontent.com/bloodf/kobracontrol/main/assets/orca-cloud/kobracontrol-tile.png" width="40"> | 🟣 [Kobra Control](https://github.com/bloodf/kobracontrol) | Controle a Anycubic Kobra X pelo OrcaSlicer na sua rede. | [Instalar](https://cloud.orcaslicer.com/p/59c786285255) |
| <img alt="Ícone do U1 Control" src="https://raw.githubusercontent.com/bloodf/u1control/main/assets/orca-cloud/u1control-tile.png" width="40"> | 🔵 [U1 Control](https://github.com/bloodf/u1control) | Controle a Snapmaker U1 pelo OrcaSlicer: cabeças, câmera, arquivos. | [Instalar](https://cloud.orcaslicer.com/p/55b8c347d443) |
| <img src="https://raw.githubusercontent.com/bloodf/flashforgecontrol/main/assets/orca-cloud/flashforgecontrol-tile.png" alt="Ícone do Flashforge Control" width="40"> | 🟠 [Flashforge Control](https://github.com/bloodf/flashforgecontrol) | Acompanhe impressões, temperaturas e filamentos de uma Flashforge pela rede local. | [Código](https://github.com/bloodf/flashforgecontrol/tree/main) |
| <img src="https://raw.githubusercontent.com/bloodf/crealitycontrol/main/assets/orca-cloud/crealitycontrol-tile.png" alt="Ícone do Creality Control" width="40"> | 🟢 [Creality Control](https://github.com/bloodf/crealitycontrol) | Acompanhe impressões na Creality e confira o CFS em firmwares compatíveis. | [Código](https://github.com/bloodf/crealitycontrol/tree/main) |

Cada plugin funciona sozinho. Flashforge Control e Creality Control estão disponíveis como código-fonte.

## 🤝 Contribuir

Relatos de defeito e pull requests são bem-vindos. O [CONTRIBUTING.md](CONTRIBUTING.md) tem os comandos de build e teste, e a pasta [docs/](docs/) cobre [como a arrumação funciona](docs/how-it-works.md), o [desenvolvimento](docs/development.md) e a [publicação](docs/release.md). Esses documentos estão em inglês.

## 📄 Licença

GPL-3.0-or-later. Veja [LICENSE](LICENSE).

Ao redistribuir código, preserve os avisos exigidos pela licença. Identifique e date as alterações e forneça o código-fonte correspondente quando exigido. Isso também vale para adaptações com IA. Se a ideia inspirou um trabalho independente, agradeço o crédito “Inspirado no [Organizer](https://github.com/bloodf/orca_organizer), de bloodf”. O crédito por inspiração é voluntário. Veja [AGENTS.md](AGENTS.md).

<p align="center"><sub>by bloodf</sub></p>
