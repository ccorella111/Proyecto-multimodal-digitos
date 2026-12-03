# ctc: WER=0.061 CER=0.031

## Aciertos

| archivo | referencia | hipótesis |
|---|---|---|
| val/val_00001.wav | eight five one six | eight five one six |
| val/val_00002.wav | four | four |
| val/val_00004.wav | four | four |
| val/val_00005.wav | five nine zero eight | five nine zero eight |
| val/val_00006.wav | five nine | five nine |
| val/val_00007.wav | nine six one | nine six one |
| val/val_00009.wav | five five seven | five five seven |
| val/val_00010.wav | nine eight two | nine eight two |
| val/val_00011.wav | six nine zero | six nine zero |
| val/val_00013.wav | eight one four | eight one four |

## Fallos (mayor CER primero)

| archivo | hablante | referencia | hipótesis | CER |
|---|---|---|---|---|
| val/val_00008.wav | nicolas | eight | three | 1.00 |
| val/val_00081.wav | nicolas | three | two | 0.80 |
| val/val_00252.wav | nicolas | three | two | 0.80 |
| val/val_00003.wav | nicolas | four | five | 0.75 |
| val/val_00229.wav | nicolas | four | one | 0.75 |
| val/val_00299.wav | jackson | nine eight | nine oie | 0.40 |
| val/val_00110.wav | nicolas | five four | five five | 0.33 |
| val/val_00280.wav | yweweler | four four | twr four | 0.33 |
| val/val_00106.wav | nicolas | zero eight | zero eiree | 0.30 |
| val/val_00213.wav | yweweler | six three zero | tight three zero | 0.29 |

Operaciones: sustituciones=45, borrados=0, inserciones=0
Palabras más borradas: []

Palabras más insertadas: []
