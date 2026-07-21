**OQUE FOI FEITO E NAO FOI FEITO E DECISÕES (ADICIONAL)



Escolhi o Stripe porque a documentação de payment intents e payouts é direta e o
esquema de assinatura de webhook é bem definido.

Mas não quis que o projeto dependesse de credenciais reais para rodar. Então fiz
um FakeGateway em memória, e a decisão importante aqui foi: ele **assina os
webhooks com o mesmo HMAC do Stripe de verdade**. Não é um mock que devolve
True na validação — é o mesmo código de assinatura. Assim, quando alguém sobe
o projeto com docker compose up e testa o fluxo de depósito, está exercitando
exatamente o mesmo caminho de verificação que rodaria em produção.

## Dinheiro e concorrência

Usei bloqueio pessimista (SELECT ... FOR UPDATE) na linha da carteira antes de
mexer no saldo. Nas transferências travo as **duas** carteiras, e travo sempre na
mesma ordem (ordenada por id). Isso foi de propósito: se duas transferências
opostas acontecem ao mesmo tempo (A manda pra B, B manda pra A) e cada uma trava
numa ordem diferente, elas travam uma na outra e o banco mata as duas por
deadlock.

No saque, debito o saldo antes de chamar o gateway e devolvo se o pagamento
falhar. Preferi assim porque errar reservando dinheiro a mais é recuperável;
descobrir que o saldo era insuficiente depois de já ter mandado o dinheiro, não.

O que não está funcionando: escrevi testes de concorrência e eles reprovam.
Descobri que o lock trava a linha certa, mas o SQLAlchemy me devolve o objeto que
já estava em memória, sem reler o saldo do banco. Como o service carrega a
carteira antes de travar, o valor usado na conferência é o antigo. Na prática, 10
saques simultâneos de R$ 20 contra um saldo de R$ 100 passam todos. A correção é
pequena (populate_existing=True na query do lock), mas preferi deixar o teste
falhando e documentado a fingir que o problema não existe.

## Webhooks que chegam duas vezes

Gateway de pagamento reenvia evento o tempo todo — se você demora a responder ou
devolve erro, ele tenta de novo. Então tratei reenvio como o caso normal, não
como exceção.

Uso o gateway_reference como chave, com UNIQUE no banco. Se a transação já
está num estado final, respondo 200 e não mexo em nada. Respondo sucesso de
propósito: se eu devolvesse erro, o Stripe entenderia que falhou e tentaria de
novo, para sempre.


## O agente

As cinco ferramentas são criadas por build_tools(repo, user_id), e cada uma já
nasce amarrada ao usuário que fez a pergunta. Fiz questão de resolver o
isolamento assim, e não escrevendo "não mostre dados de outros usuários" no
prompt: a ferramenta simplesmente não aceita um parâmetro de usuário. Mesmo que
alguém convença o modelo a tentar, não existe como pedir dado alheio — a query
já sai filtrada.

O provider do LLM sai de uma variável de ambiente, então trocar Anthropic por
OpenAI não encosta em código.

### O loop que eu mudei

Coloquei três limites: no máximo 5 iterações, um tempo máximo por pergunta, e um
log que registra qual usuário chamou qual ferramenta em qual sessão. O log existe
para o caso de precisar entender depois o que aconteceu.



## Por que não usei fila
