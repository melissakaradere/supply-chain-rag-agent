# Inventory Management Policy

> Fictional document for demo purposes.

## Safety Stock
Safety stock is calculated as: **Safety stock = Z x sigma(daily demand) x sqrt(lead time)**.
Target service levels are 98% for class A materials (Z = 2.05), 95% for class B (Z = 1.65) and 90% for class C (Z = 1.28).

## Reorder Point
Reorder point (ROP) = Average daily demand x Lead time (days) + Safety stock.
In SAP this value is entered in the "Reorder point" field of the MRP 1 view of the material master, with MRP type **VB**.

## ABC Classification
By annual consumption value: the first 80% of value is class A, the next 15% class B and the remaining 5% class C.
The classification is updated at the start of every quarter.

## Idle Stock
Stock with no movement in the last 12 months is considered **idle stock**. Idle stock is reported monthly;
usable items are transferred to the central warehouse (movement type 311), and scrap approval is requested for the rest.

## Critical Stock Alert
When available stock falls below safety stock, the planning team receives an automatic email.
