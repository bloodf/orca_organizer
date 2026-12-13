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

O Organizar do próprio OrcaSlicer trata cada objeto como o seu fecho convexo, então peças côncavas como flocos de neve, estrelas, pentes e letras ficam espaçadas como se fossem discos ou caixas. O Organizer arruma a mesa pelo contorno real de cada objeto visto de cima, então braços e dentes se encaixam e cabem mais peças. **Preencher** depois adiciona cópias dos objetos da mesa até não caber mais nada. O resultado é salvo em um arquivo de projeto novo e aberto no OrcaSlicer; o seu arquivo original nunca é alterado.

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
      <p><b>Preencha a mesa com cópias</b><br>Preencher adiciona cópias dos objetos da mesa, um objeto por vez, até não caber mais nada ou até o número que você definir.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img alt="Ajuste distância e rotação: a seção Avançado com as três opções de rotação e o máximo de cópias" src="assets/orca-cloud/orca_organizer-feature-03-spacing-pt-BR.png" width="100%">
      <p><b>Ajuste distância e rotação</b><br>Defina a folga em milímetros e escolha rotação automática, só passos de 90° ou nenhuma rotação.</p>
    </td>
    <td width="50%" valign="top">
      <img alt="Revise a mesa organizada: o resultado com 14 objetos posicionados e a cópia salva" src="assets/orca-cloud/orca_organizer-feature-04-review-pt-BR.png" width="100%">
      <p><b>Revise a mesa organizada</b><br>O resultado abre como um arquivo de projeto novo, e o painel lista o que foi posicionado e o que não coube.</p>
    </td>
  </tr>
</table>

| | Recurso | O que você ganha |
|---|---|---|
| | Balanços | Cada contorno é o modelo 3D inteiro projetado para baixo, então nada é colocado embaixo do balanço de outra peça. |
| | Borda da mesa e áreas excluídas | O espaçamento também vale para a borda da mesa e para as áreas excluídas da impressora. |
| | Torre de limpeza | Em mesas multicoloridas com a torre de limpeza (prime tower) ligada, a área dela fica livre, com o brim. A profundidade é uma estimativa até fatiar. |
| | Impressão por objeto | As peças ficam afastadas pelo menos o raio de folga da extrusora e são arrumadas como fechos convexos, porque é isso que o Orca confere. |
| | Padrões repetidos | Para cópias da mesma peça, o plugin mede o quanto duas cópias se encaixam, cobre a mesa com esse padrão e encaixa o resto nos vãos. |
| | Nova tentativa mais fina | Se sobrarem peças, a mesa é tentada mais uma vez em uma grade de 0,25 mm, que deixa formas justas se encaixarem. |
| | Quantidade do pedido | *Máximo de cópias ao preencher* para o Preencher em um número definido, 12 para um pedido de 12. Vazio preenche a mesa, até 300 cópias por execução. |
| | Ajustes lembrados | O espaçamento, a rotação e o máximo de cópias da última execução voltam depois de reiniciar o OrcaSlicer. |
| | Progresso e Cancelar | A execução mostra a fase e a contagem. **Cancelar** para no próximo ponto de verificação, e nada é gravado nem aberto. |
| | O resto não muda | Cores, pintura, modificadores, ajustes por objeto e as outras mesas ficam como estão. |
| | Linha de comando | O núcleo de encaixe também roda em arquivos 3MF fora do OrcaSlicer. Veja [como funciona](docs/how-it-works.md#command-line) (em inglês). |

<a id="-como-usar"></a>
## 🛠️ Como usar

1. Selecione no OrcaSlicer a mesa que você quer arrumar.
2. Clique na aba **Organizer** da janela principal. Ela mostra o projeto e a mesa selecionada, e acompanha a sua seleção.
3. Ajuste o **Espaçamento entre peças** e clique em **Arrumar placa N**. Para também adicionar cópias, clique em **Preencher placa N**.
4. Aceite o pedido de permissão para abrir programas na primeira vez. É assim que o plugin abre a cópia arrumada.
5. Leia o resultado. Ele diz quantas peças foram posicionadas, lista as que não couberam (elas vão para uma fileira acima da mesa) e diz se o OrcaSlicer recebeu o pedido para abrir a cópia. **Abrir no OrcaSlicer** carrega a cópia, e **Copiar caminho** informa onde ela foi salva.
6. Fatie e confira a mesa no OrcaSlicer antes de imprimir.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/orca_organizer-screen-advanced-dark-pt-BR.png">
    <img alt="A aba Organizer com Avançado aberto: Qualquer ângulo, Só passos de 90°, Não girar e Máximo de cópias ao preencher" src="assets/readme/orca_organizer-screen-advanced-light-pt-BR.png" width="100%">
  </picture>
</p>

Em **Avançado**, *Só passos de 90°* gira as peças só em quartos de volta, então peças que estão no esquadro da mesa continuam no esquadro. *Não girar* desliga a rotação e só move as peças. Nos dois casos cabem menos peças do que com *Qualquer ângulo*.

Onde o OrcaSlicer não tem abas de plugin, clique em **Run** no *Shape-Aware Arrange* na janela **Plugins** (veja [Instalação](#-instalação)). Ele abre os mesmos controles em um painel encaixado à direita, e as duas entradas compartilham uma só execução.

O espaçamento é a folga entre os contornos das peças vistos de cima e nunca fica menor do que o pedido. As posições ficam em uma grade de 0,5 mm, então a folga real costuma ser cerca de 1 mm maior, até cerca de 2 mm em bordas inclinadas. Os detalhes de cada etapa estão em [como funciona](docs/how-it-works.md) (em inglês).

## 🔒 Privacidade e segurança

O Organizer trabalha no seu computador e não faz nenhuma conexão de rede. O painel é uma página offline embutida no arquivo do plugin, e os testes a carregam sob uma política de segurança de conteúdo que não permite conexões. O próprio OrcaSlicer baixa `numpy` e `pillow` quando o plugin é instalado pela primeira vez.

Ele lê o projeto aberto pedindo ao OrcaSlicer que exporte uma cópia, com as alterações não salvas. Ele grava só na pasta de armazenamento do plugin: as cópias arrumadas (`<projeto>-arranged-<data>-<hora>-<id>.3mf`), o `settings.json` com o último espaçamento, rotação e máximo de cópias (mais um arquivo `settings.json.lock` usado enquanto ele é salvo), o ícone do painel `organizer-icon.png`, arquivos `*.tmp` temporários durante a gravação, e uma cópia do projeto em `jobs/<id>/` para cada execução. A cópia de uma execução concluída ou cancelada é removida; a de uma execução que falhou fica guardada para diagnóstico. Ele mantém as 10 cópias mais novas e remove as com mais de 30 dias.

Ele nunca altera o seu arquivo de projeto original, nunca grava por cima de uma cópia arrumada anterior e só apaga uma quando você pede (veja abaixo). Ele pede duas permissões: threads, para trabalhar em segundo plano, e abrir programas, para pedir ao OrcaSlicer que abra a cópia arrumada.

O contorno é só a geometria do modelo. Brim, suportes, skirt e movimentos de deslocamento não entram na conta, e a torre de limpeza é uma estimativa. O resultado é uma arrumação, não uma verificação de impressão.

## ❓ Perguntas frequentes

<details>
<summary>Por que ele abre uma cópia em vez de mover as peças no meu projeto?</summary>

Os plugins do OrcaSlicer 2.5 conseguem ler o modelo, mas não mover objetos. O plugin exporta uma cópia do projeto, reescreve só as posições dos objetos nela, salva em um arquivo novo e pede ao OrcaSlicer que o abra.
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

Na pasta de armazenamento do plugin. O resultado mostra o caminho completo, e <b>Copiar caminho</b> o copia. <b>Cópias salvas</b>, abaixo dos controles do Organizer, mostra quantas cópias a pasta tem e o tamanho delas. <b>Remover cópias com mais de 7 dias</b> remove essas cópias depois que você confirma; as mais novas e a cópia aberta no OrcaSlicer ficam. O plugin nunca remove uma cópia sozinho.
</details>

<details>
<summary>Quanto tempo leva uma execução?</summary>

Uma mesa em que todas as peças cabem leva alguns segundos. Uma mesa cheia, em que sobram peças, leva cerca de 20 segundos (18 flocos de neve de 80 mm), porque a tentativa mais fina também roda. O trabalho roda em segundo plano, e o OrcaSlicer continua utilizável.
</details>

<details>
<summary>Ele considera brim, suportes e a torre de limpeza?</summary>

Brim, suportes e skirt não entram no contorno. A área da torre de limpeza fica livre em mesas multicoloridas, mas a profundidade dela só é conhecida depois de fatiar, então o plugin reserva uma estimativa pelo menos tão funda quanto a torre é larga. Confira a mesa no OrcaSlicer depois de fatiar.
</details>

<details>
<summary>A cópia arrumada abriu em uma segunda janela do OrcaSlicer.</summary>

É o padrão do OrcaSlicer no macOS, Windows e Linux: um projeto aberto de fora vai para uma nova janela, a menos que o modo de instância única esteja ligado (Preferências). O seu projeto original continua aberto, sem mudanças, na primeira janela. O OrcaSlicer ainda não oferece aos plugins um jeito de carregar um projeto na janela atual. Se nenhum executável for encontrado, o painel mostra o caminho do arquivo para você abrir à mão.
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

Cada plugin funciona sozinho; instalados juntos, compartilham dados onde ajuda.

## 🤝 Contribuir

Relatos de defeito e pull requests são bem-vindos. O [CONTRIBUTING.md](CONTRIBUTING.md) tem os comandos de build e teste, e a pasta [docs/](docs/) cobre [como a arrumação funciona](docs/how-it-works.md), o [desenvolvimento](docs/development.md) e a [publicação](docs/release.md). Esses documentos estão em inglês.

## 📄 Licença

GPL-3.0-or-later. Veja [LICENSE](LICENSE).

<p align="center"><sub>by bloodf</sub></p>
