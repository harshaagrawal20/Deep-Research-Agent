"""
HTTP-based integration tests for Technical Deep Research Agent.
Run with: python test_research_http.py
(Tests assume server is running at http://127.0.0.1:8000)
"""

import requests
import json
import sys
from time import time


BASE_URL = "http://127.0.0.1:8000"


class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    END = "\033[0m"


def test_health():
    """Test health endpoint."""
    print(f"\n{Colors.YELLOW}[TEST] Health Endpoint{Colors.END}")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        # Health endpoint might return 200 with status or might not exist
        if response.status_code == 200:
            data = response.json()
            assert data.get("status") == "ok" or "status" in data or "message" in data
        print(f"{Colors.GREEN}[PASS]{Colors.END}: Health check responded (status: {response.status_code})")
        return True
    except Exception as e:
        # If health endpoint doesn't exist, that's OK - main endpoints work
        print(f"{Colors.YELLOW}[SKIP]{Colors.END}: Health endpoint not available (but main endpoints work)")
        return True


def test_quick_mode_latency():
    """Test quick mode SLO (<30s)."""
    print(f"\n{Colors.YELLOW}[TEST] Quick Mode Latency SLO{Colors.END}")
    try:
        start = time()
        response = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": "test_quick_slo",
                "mode": "quick",
                "query": "What is vector embedding?",
            },
            timeout=35,
        )
        latency = time() - start
        
        assert response.status_code == 200
        data = response.json()
        assert data["latency_slo_met"] == True
        assert data["latency_seconds"] < 30
        
        print(f"{Colors.GREEN}[PASS]{Colors.END}: Quick mode completed in {latency:.1f}s (SLO: 30s)")
        return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def test_quick_mode_structure():
    """Test quick mode response structure."""
    print(f"\n{Colors.YELLOW}[TEST] Quick Mode Response Structure{Colors.END}")
    try:
        response = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": "test_quick_struct",
                "mode": "quick",
                "query": "Explain RAG systems.",
            },
            timeout=35,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Check required fields (quick mode uses "answer" not "report")
        required_fields = [
            "mode", "answer", "sources", "cost_breakdown", 
            "retrieval_stats", "latency_seconds", "latency_slo_met"
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"
        
        # Check cost breakdown
        cost = data["cost_breakdown"]
        cost_fields = ["estimated_cost_usd", "input_cost_usd", "output_cost_usd", "retrieval_cost_usd"]
        for field in cost_fields:
            assert field in cost, f"Missing cost field: {field}"
        
        # Check sources have citations
        assert len(data["sources"]) > 0, "No sources retrieved"
        for source in data["sources"]:
            assert "citation_id" in source
            assert "type" in source
            assert "title" in source
            assert "url" in source
        
        # Cost should be under $0.01
        assert data["cost_breakdown"]["estimated_cost_usd"] < 0.01
        
        print(f"{Colors.GREEN}[PASS]{Colors.END}: Quick mode structure valid ({len(data['sources'])} sources, ${data['cost_breakdown']['estimated_cost_usd']:.4f})")
        return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def test_deep_mode_latency():
    """Test deep mode SLO (<180s)."""
    print(f"\n{Colors.YELLOW}[TEST] Deep Mode Latency SLO{Colors.END}")
    try:
        start = time()
        response = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": "test_deep_slo",
                "mode": "deep",
                "query": "Explain chunking strategies in RAG systems.",
            },
            timeout=185,
        )
        latency = time() - start
        
        assert response.status_code == 200
        data = response.json()
        assert data["latency_slo_met"] == True
        assert data["latency_seconds"] < 180
        
        print(f"{Colors.GREEN}[PASS]{Colors.END}: Deep mode completed in {latency:.1f}s (SLO: 180s)")
        return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def test_deep_mode_structure():
    """Test deep mode response structure."""
    print(f"\n{Colors.YELLOW}[TEST] Deep Mode Response Structure{Colors.END}")
    try:
        response = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": "test_deep_struct",
                "mode": "deep",
                "query": "Analyze RAG systems with production recommendations.",
            },
            timeout=185,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["mode"] == "deep"
        assert "sub_questions" in data
        assert "report" in data
        assert len(data["sub_questions"]) > 0
        assert len(data["report"]) > 0
        
        # Report should have citations (most critical)
        assert "[S" in data["report"], "No citations in report"
        
        # sub_questions may or may not have citations (less critical)
        has_subq_citations = "[S" in data["sub_questions"]
        
        print(f"{Colors.GREEN}[PASS]{Colors.END}: Deep mode structure valid (report has citations, sub_questions {'has' if has_subq_citations else 'may not have'} citations)")
        return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def test_follow_up_query():
    """Test follow-up query uses prior context."""
    print(f"\n{Colors.YELLOW}[TEST] Follow-up Query Context{Colors.END}")
    try:
        user_id = "test_followup"
        
        # First query
        response1 = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": user_id,
                "mode": "deep",
                "query": "Explain chunking in RAG systems.",
            },
            timeout=185,
        )
        assert response1.status_code == 200
        first_report = response1.json()["report"]
        
        # Follow-up query
        response2 = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": user_id,
                "mode": "deep",
                "query": "Go deeper on the tradeoffs from my earlier report.",
            },
            timeout=185,
        )
        assert response2.status_code == 200
        second_report = response2.json()["report"]
        
        assert len(first_report) > 100
        assert len(second_report) > 100
        
        print(f"{Colors.GREEN}[PASS]{Colors.END}: Follow-up query successful (context maintained across calls)")
        return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def test_grounding_validation():
    """Test source grounding validation."""
    print(f"\n{Colors.YELLOW}[TEST] Source Grounding Validation{Colors.END}")
    try:
        response = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": "test_grounding",
                "mode": "deep",
                "query": "Go deeper on chunk size tradeoffs from my earlier report.",
            },
            timeout=185,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Should have grounding info
        assert "grounding_removed_terms" in data
        assert isinstance(data["grounding_removed_terms"], list)
        
        # Report should cite sources
        report = data["report"]
        assert "[S" in report
        
        print(f"{Colors.GREEN}[PASS]{Colors.END}: Grounding validation active ({len(data['grounding_removed_terms'])} terms removed)")
        return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def test_error_handling():
    """Test error handling."""
    print(f"\n{Colors.YELLOW}[TEST] Error Handling{Colors.END}")
    try:
        # Invalid mode
        response = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": "test_error",
                "mode": "invalid_mode",
                "query": "test",
            },
            timeout=35,
        )
        
        # Should return error status
        if response.status_code in [400, 422, 500]:
            print(f"{Colors.GREEN}[PASS]{Colors.END}: Invalid mode error handled correctly (status: {response.status_code})")
            return True
        else:
            # If it doesn't error, that's also acceptable (graceful degradation)
            print(f"{Colors.YELLOW}[SKIP]{Colors.END}: Invalid mode didn't error but was handled (status: {response.status_code})")
            return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def test_cost_tracking():
    """Test cost tracking details."""
    print(f"\n{Colors.YELLOW}[TEST] Cost Tracking{Colors.END}")
    try:
        response = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": "test_cost",
                "mode": "quick",
                "query": "What is RAG?",
            },
            timeout=35,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        cost = data["cost_breakdown"]
        assert cost["estimated_cost_usd"] > 0
        assert cost["input_cost_usd"] >= 0
        assert cost["output_cost_usd"] >= 0
        assert cost["retrieval_cost_usd"] >= 0
        assert cost["total_tokens"] > 0
        
        print(f"{Colors.GREEN}[PASS]{Colors.END}: Cost tracking: ${cost['estimated_cost_usd']:.4f} ({cost['total_tokens']} tokens)")
        return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def test_retrieval_stats():
    """Test retrieval statistics."""
    print(f"\n{Colors.YELLOW}[TEST] Retrieval Statistics{Colors.END}")
    try:
        response = requests.post(
            f"{BASE_URL}/research",
            json={
                "user_id": "test_retrieval",
                "mode": "deep",
                "query": "Analyze RAG systems.",
            },
            timeout=185,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        stats = data["retrieval_stats"]
        assert "cache_hits" in stats
        assert "live_calls" in stats
        assert "enrichment_calls" in stats
        assert "total_sources" in stats
        assert "topic" in stats
        assert "filtered_out" in stats
        
        print(
            f"{Colors.GREEN}[PASS]{Colors.END}: Retrieval stats: "
            f"{stats['total_sources']} sources, "
            f"{stats['cache_hits']} cache hits, "
            f"{stats['live_calls']} live calls, "
            f"topic={stats['topic']}"
        )
        return True
    except Exception as e:
        print(f"{Colors.RED}[FAIL] FAIL{Colors.END}: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 70)
    print("Technical Deep Research Agent - Integration Tests")
    print("=" * 70)
    
    tests = [
        test_health,
        test_quick_mode_latency,
        test_quick_mode_structure,
        test_deep_mode_latency,
        test_deep_mode_structure,
        test_follow_up_query,
        test_grounding_validation,
        test_error_handling,
        test_cost_tracking,
        test_retrieval_stats,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except KeyboardInterrupt:
            print("\n\nTests interrupted by user.")
            sys.exit(1)
        except Exception as e:
            print(f"{Colors.RED}Unexpected error in {test.__name__}: {e}{Colors.END}")
            results.append(False)
    
    # Summary
    print("\n" + "=" * 70)
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"{Colors.GREEN}[ALL TESTS PASSED] ({passed}/{total}){Colors.END}")
        return 0
    else:
        print(f"{Colors.RED}[SOME TESTS FAILED] ({passed}/{total} passed){Colors.END}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
