from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.domain.schemas.agent_result_schema import AgentResult


class ResponseFormatter:
    """
    Standardizes formatted outputs from agent/tool results before final API mapping.

    Output contract:
    {
        "domain": str | None,
        "response_text": str,
        "structured_payload": dict | None,
        "sources": list,
        "follow_up_options": list[str],
        "warnings": list[str],
        "error": str | None
    }
    """

    def format(
        self,
        agent_results: List[AgentResult],
        final_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not agent_results:
            return self._empty_response(final_answer=final_answer)

        normalized = [self._normalize_result(r) for r in agent_results if r]
        domains = [r.intent for r in normalized if r.intent]

        if len(normalized) == 1:
            single = normalized[0]
            domain = (single.intent or "").upper()

            if domain == "HR":
                return self._format_hr(single, final_answer)
            if domain == "IT":
                return self._format_it(single, final_answer)
            if domain == "POLICY":
                return self._format_policy(single, final_answer)
            if domain in {"SMALL_TALK", "GENERIC"}:
                return self._format_smalltalk(single, final_answer)

            return self._format_generic(single, final_answer)

        return self._format_multi_intent(normalized, final_answer, domains)

    # ------------------------------------------------------------------
    # Domain formatters
    # ------------------------------------------------------------------

    def _format_hr(
        self,
        result: AgentResult,
        final_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        data = result.structured_data or {}
        leave_rows = self._extract_leave_rows(data)

        payload = {
            "type": "hr_response",
            "cards": [],
            "tables": [],
            "meta": {},
        }

        if leave_rows:
            payload["tables"].append(
                {
                    "table_type": "leave_balance",
                    "title": "Leave Balance",
                    "columns": [
                        "leave_type",
                        "allocated",
                        "taken",
                        "pending",
                        "balance",
                    ],
                    "rows": leave_rows,
                }
            )

        as_of_date = self._extract_leave_as_of_date(data)
        totals = self._extract_leave_totals(data)
        payload["meta"] = {
            "as_of_date": as_of_date,
            **totals,
        }

        return {
            "domain": "HR",
            "response_text": final_answer or result.answer_text,
            "structured_payload": payload,
            "sources": result.citations,
            "follow_up_options": self._merge_followups(
                result.next_actions,
                [
                    "Show leave type details",
                    "Check leave history",
                    "Apply for leave",
                ],
            ),
            "warnings": result.warnings,
            "error": result.error,
        }

    def _format_it(
        self,
        result: AgentResult,
        final_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        data = result.structured_data or {}
        ticket_card = self._extract_ticket_card(data)

        payload = {
            "type": "it_response",
            "cards": [],
            "tables": [],
            "meta": {},
        }

        if ticket_card:
            payload["cards"].append(
                {
                    "card_type": "ticket",
                    "title": "IT Ticket",
                    **ticket_card,
                }
            )

        return {
            "domain": "IT",
            "response_text": final_answer or result.answer_text,
            "structured_payload": payload,
            "sources": result.citations,
            "follow_up_options": self._merge_followups(
                result.next_actions,
                [
                    "Check ticket status",
                    "Raise another IT issue",
                    "Show ticket details",
                ],
            ),
            "warnings": result.warnings,
            "error": result.error,
        }

    def _format_policy(
        self,
        result: AgentResult,
        final_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        data = result.structured_data or {}
        answer_text = final_answer or result.answer_text

        payload = {
            "type": "policy_response",
            "cards": [],
            "tables": [],
            "meta": {
                "document_name": data.get("document_name"),
                "section": data.get("section"),
                "page": data.get("page"),
                "policy_query_mode": data.get("policy_query_mode"),
                "structured_result": data.get("structured_result"),
            },
        }

        # ✅ NEW: Detect and parse markdown tables from answer_text
        if answer_text and "|" in answer_text:
            parsed_tables = self._parse_markdown_tables(answer_text)
            if parsed_tables:
                payload["tables"].extend(parsed_tables)

        return {
            "domain": "POLICY",
            "response_text": answer_text,
            "structured_payload": payload,
            "sources": result.citations,
            "follow_up_options": self._merge_followups(
                result.next_actions,
                [
                    "Show source section",
                    "Summarize this policy",
                    "Find related policy",
                ],
            ),
            "warnings": result.warnings,
            "error": result.error,
        }

    def _format_smalltalk(
        self,
        result: AgentResult,
        final_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "domain": result.intent or "SMALL_TALK",
            "response_text": final_answer or result.answer_text,
            "structured_payload": {
                "type": "plain_text",
                "cards": [],
                "tables": [],
                "meta": {},
            },
            "sources": result.citations,
            "follow_up_options": result.next_actions or [],
            "warnings": result.warnings,
            "error": result.error,
        }

    def _format_generic(
        self,
        result: AgentResult,
        final_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "domain": result.intent,
            "response_text": final_answer or result.answer_text,
            "structured_payload": {
                "type": "generic_response",
                "cards": [],
                "tables": [],
                "meta": result.structured_data or {},
            },
            "sources": result.citations,
            "follow_up_options": result.next_actions or [],
            "warnings": result.warnings,
            "error": result.error,
        }

    def _format_multi_intent(
        self,
        results: List[AgentResult],
        final_answer: Optional[str],
        domains: List[str],
    ) -> Dict[str, Any]:
        cards: List[Dict[str, Any]] = []
        tables: List[Dict[str, Any]] = []
        sources: List[Any] = []
        warnings: List[str] = []
        follow_ups: List[str] = []

        for result in results:
            domain = (result.intent or "").upper()
            data = result.structured_data or {}

            if domain == "HR":
                rows = self._extract_leave_rows(data)
                if rows:
                    tables.append(
                        {
                            "table_type": "leave_balance",
                            "title": "Leave Balance",
                            "domain": "HR",
                            "columns": [
                                "leave_type",
                                "allocated",
                                "taken",
                                "pending",
                                "balance",
                            ],
                            "rows": rows,
                            "meta": {
                                "as_of_date": self._extract_leave_as_of_date(data),
                                **self._extract_leave_totals(data),
                            },
                        }
                    )

            elif domain == "IT":
                ticket_card = self._extract_ticket_card(data)
                if ticket_card:
                    cards.append(
                        {
                            "card_type": "ticket",
                            "title": "IT Ticket",
                            "domain": "IT",
                            **ticket_card,
                        }
                    )

            elif domain == "POLICY":
                cards.append(
                    {
                        "card_type": "policy_reference",
                        "title": "Policy Reference",
                        "domain": "POLICY",
                        "document_name": data.get("document_name"),
                        "section": data.get("section"),
                        "page": data.get("page"),
                    }
                )

            sources.extend(result.citations or [])
            warnings.extend(result.warnings or [])
            follow_ups.extend(result.next_actions or [])

        return {
            "domain": "MULTI_INTENT",
            "response_text": final_answer or self._join_answers(results),
            "structured_payload": {
                "type": "multi_intent_response",
                "domains": self._dedupe(domains),
                "cards": cards,
                "tables": tables,
                "meta": {},
            },
            "sources": self._dedupe_objects(sources),
            "follow_up_options": self._merge_followups(
                follow_ups,
                [
                    "Show HR details",
                    "Show IT details",
                    "Continue with related help",
                ],
            ),
            "warnings": self._dedupe(warnings),
            "error": self._first_error(results),
        }

    # ------------------------------------------------------------------
    # Extraction helpers
    # ------------------------------------------------------------------

    def _normalize_result(self, result: AgentResult) -> AgentResult:
        if result.structured_data is None:
            result.structured_data = {}
        if result.tool_calls is None:
            result.tool_calls = []
        if result.citations is None:
            result.citations = []
        if result.warnings is None:
            result.warnings = []
        if result.next_actions is None:
            result.next_actions = []
        return result

    def _extract_leave_rows(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []

        leave_balance = data.get("leave_balance") or data.get("leaveBalance") or []
        if isinstance(leave_balance, dict):
            leave_balance = [leave_balance]

        for item in leave_balance:
            balances = item.get("leaveBalances") or item.get("balances") or []
            for balance in balances:
                rows.append(
                    {
                        "leave_type": balance.get("leaveType") or balance.get("leave_type"),
                        "allocated": balance.get("totalAllocated") or balance.get("allocated"),
                        "taken": balance.get("taken"),
                        "pending": balance.get("pending"),
                        "balance": balance.get("balance"),
                    }
                )

        return rows

    def _extract_leave_as_of_date(self, data: Dict[str, Any]) -> Optional[str]:
        leave_balance = data.get("leave_balance") or []
        if isinstance(leave_balance, list) and leave_balance:
            return leave_balance[0].get("asOfDate") or leave_balance[0].get("as_of_date")
        return None

    def _extract_leave_totals(self, data: Dict[str, Any]) -> Dict[str, Any]:
        leave_balance = data.get("leave_balance") or []
        if isinstance(leave_balance, list) and leave_balance:
            first = leave_balance[0]
            return {
                "total_leave_balance": first.get("totalLeaveBalance"),
                "total_leave_taken": first.get("totalLeaveTaken"),
                "total_leave_pending": first.get("totalLeavePending"),
            }
        return {}

    def _extract_ticket_card(self, data: Dict[str, Any]) -> Dict[str, Any]:
        ticket = data.get("ticket_details") or data.get("ticket") or {}

        return {
            "ticket_id": ticket.get("ticketId") or ticket.get("ticket_id"),
            "status": ticket.get("status"),
            "priority": data.get("priority"),
            "issue": data.get("issue"),
            "creation_status": data.get("creation_status"),
        }

    def _parse_markdown_tables(self, text: str) -> List[Dict[str, Any]]:
        """
        Detects and parses markdown tables from text.
        Markdown table format:
        | Header 1 | Header 2 |
        |----------|----------|
        | Value 1  | Value 2  |
        """
        tables: List[Dict[str, Any]] = []
        lines = text.split("\n")

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # Check if line looks like a markdown table header (contains |)
            if "|" in line and i + 1 < len(lines):
                separator = lines[i + 1].strip()

                # Check if next line is a separator (|---|---|... pattern)
                if "|" in separator and all(
                    c in "-| " for c in separator
                ):
                    # ✅ This is a markdown table
                    headers = self._parse_markdown_row(line)
                    rows = []

                    # Parse all consecutive data rows
                    j = i + 2
                    while j < len(lines):
                        data_line = lines[j].strip()
                        if "|" not in data_line:
                            break
                        row = self._parse_markdown_row(data_line)
                        if row and len(row) == len(headers):
                            rows.append(dict(zip(headers, row)))
                        j += 1

                    if headers and rows:
                        tables.append(
                            {
                                "table_type": "policy_data_table",
                                "title": "Policy Details",
                                "columns": headers,
                                "rows": rows,
                            }
                        )
                    i = j
                    continue

            i += 1

        return tables

    def _parse_markdown_row(self, row_text: str) -> List[str]:
        """
        Parses a markdown table row and extracts cell values.
        Example: "| Value 1 | Value 2 |" → ["Value 1", "Value 2"]
        """
        cells = row_text.split("|")[1:-1]  # Remove leading/trailing empty strings
        return [cell.strip() for cell in cells]

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    def _join_answers(self, results: List[AgentResult]) -> str:
        parts = [r.answer_text.strip() for r in results if r.answer_text and r.answer_text.strip()]
        if not parts:
            return "No response generated."
        return "\n\n".join(self._dedupe(parts))

    def _first_error(self, results: List[AgentResult]) -> Optional[str]:
        for result in results:
            if result.error:
                return result.error
        return None

    def _merge_followups(self, dynamic_items: List[str], defaults: List[str]) -> List[str]:
        merged = []
        for item in (dynamic_items or []) + defaults:
            if item and item not in merged:
                merged.append(item)
        return merged[:5]

    def _dedupe(self, items: List[Any]) -> List[Any]:
        output = []
        seen = set()
        for item in items or []:
            key = str(item)
            if key not in seen:
                seen.add(key)
                output.append(item)
        return output

    def _dedupe_objects(self, items: List[Any]) -> List[Any]:
        output = []
        seen = set()
        for item in items or []:
            key = repr(item)
            if key not in seen:
                seen.add(key)
                output.append(item)
        return output

    def _empty_response(self, final_answer: Optional[str] = None) -> Dict[str, Any]:
        return {
            "domain": None,
            "response_text": final_answer or "No response generated.",
            "structured_payload": {
                "type": "empty_response",
                "cards": [],
                "tables": [],
                "meta": {},
            },
            "sources": [],
            "follow_up_options": [],
            "warnings": [],
            "error": None,
        }
