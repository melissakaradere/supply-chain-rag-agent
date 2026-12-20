# Procurement Procedure (Example Corp.)

> Fictional procedure for demo purposes.

## 1. Creating a Purchase Requisition (PR)
All material and service needs are created in SAP as a purchase requisition (PR) with transaction **ME51N**.
The requester must enter the material number, quantity, requested delivery date and cost center.
Items without a material number are entered as text items with a material group.

## 2. Approval Limits
- Requests up to 50,000 TRY are approved by the department manager.
- Requests between 50,000 and 250,000 TRY also need approval from the procurement manager.
- Requests above 250,000 TRY require approval from the deputy general manager.
Approvals are done through the SAP release strategy; approval by email is not valid.

## 3. Urgent Purchases
For urgent needs that would stop production, the request is created with priority "Urgent" and the procurement team is informed by phone.
One quotation is enough for urgent requests, but the requester must upload a justification form within 2 business days.

## 4. Collecting Quotations
For non-urgent purchases above 50,000 TRY, quotations from at least **3 suppliers** are mandatory.
Quotations are collected in SAP Ariba and the comparison sheet is attached to the PR.

## 5. Creating the Purchase Order (PO)
Approved PRs are converted into purchase orders by a buyer with **ME21N**.
For contract materials, the PO references the outline agreement (ME31K).
Open requisitions are tracked with the ME5A report and contracts with ME3L.
