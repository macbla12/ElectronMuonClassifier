// ============================================================================
//  PlotROC.C  -  PORÓWNANIE KLASYFIKATORÓW W ROOT:
//                1) eff(mu) vs 1 - eff(e) oraz 1 - eff(pi)
//                2) odrzucenie 1/eff na skali log (jak na wykresie wzorcowym)
//                3) ROC e vs mu (oraz pi)
//
//  Uruchomienie:
//      root -l -b -q 'PlotROC.C+'
// ============================================================================

#include <TCanvas.h>
#include <TFile.h>
#include <TGraph.h>
#include <TH1.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TMultiGraph.h>
#include <TROOT.h>
#include <TStyle.h>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

struct ClassifierInput {
   std::string label;
   std::string fileMu;
   std::string fileE;
   std::string filePi;
   int         color;
   int         markerStyle;
};

struct RocCurves {
   TGraph* gOneMinusEffE = nullptr;
   TGraph* gOneMinusEffPi = nullptr;
   TGraph* gRejE = nullptr;
   TGraph* gRejPi = nullptr;
   TGraph* gRocE = nullptr;   // eff(mu) vs eff(e)
   TGraph* gRocPi = nullptr;  // eff(mu) vs eff(pi)
};

// Liczy tablice wydajności eff(cut) dla kolejnych lewych krawędzi binów
// (odpowiada cięciu score >= cut)
std::vector<double> ComputeEffArray(const std::string& filePath,
                                    const std::string& histName = "classifier/response_track_fine")
{
   TFile f(filePath.c_str(), "READ");
   if (f.IsZombie()) {
      std::cerr << "[ERROR] Nie mozna otworzyc pliku: " << filePath << "\n";
      return {};
   }

   auto* h = dynamic_cast<TH1*>(f.Get(histName.c_str()));
   if (!h) {
      std::cerr << "[ERROR] Brak histogramu '" << histName << "' w " << filePath << "\n";
      return {};
   }

   const int nb = h->GetNbinsX();
   const double total = h->Integral(1, nb + 1);
   if (total <= 0.0) {
      std::cerr << "[WARN] Histogram pusty w " << filePath << "\n";
      return {};
   }

   std::vector<double> eff(nb + 1, 0.0);
   double cumAbove = h->GetBinContent(nb + 1);  // overflow
   for (int i = nb; i >= 1; --i) {
      cumAbove += h->GetBinContent(i);
      eff[i - 1] = cumAbove / total;
   }
   eff[nb] = 0.0;

   return eff;
}

RocCurves BuildCurves(const ClassifierInput& cfgIn, double minEffMuForRej = 0.5)
{
   RocCurves out;
   auto effMu = ComputeEffArray(cfgIn.fileMu);
   auto effE  = ComputeEffArray(cfgIn.fileE);
   auto effPi = ComputeEffArray(cfgIn.filePi);

   if (effMu.empty() || effE.empty() || effPi.empty()) return out;

   const int n = static_cast<int>(effMu.size());
   out.gOneMinusEffE  = new TGraph();
   out.gOneMinusEffPi = new TGraph();
   out.gRejE          = new TGraph();
   out.gRejPi         = new TGraph();
   out.gRocE          = new TGraph();
   out.gRocPi         = new TGraph();

   int idx1mE = 0, idx1mPi = 0, idxRejE = 0, idxRejPi = 0, idxRocE = 0, idxRocPi = 0;
   double minMuE = 1.0, minMuPi = 1.0;

   for (int i = 0; i < n; ++i) {
      const double mu = effMu[i];
      const double e  = effE[i];
      const double pi = effPi[i];

      out.gOneMinusEffE->SetPoint(idx1mE++, mu, 1.0 - e);
      out.gOneMinusEffPi->SetPoint(idx1mPi++, mu, 1.0 - pi);

      out.gRocE->SetPoint(idxRocE++, mu, e);
      out.gRocPi->SetPoint(idxRocPi++, mu, pi);

      if (mu >= minEffMuForRej) {
         if (e > 0.0) {
            out.gRejE->SetPoint(idxRejE++, mu, 1.0 / e);
            if (mu < minMuE) minMuE = mu;
         }
         if (pi > 0.0) {
            out.gRejPi->SetPoint(idxRejPi++, mu, 1.0 / pi);
            if (mu < minMuPi) minMuPi = mu;
         }
      }
   }

   std::cout << "[" << cfgIn.label << "] Rej 1/eff_e  osiaga eff_mu do: " << minMuE
             << " (punktow: " << idxRejE << ")\n";
   std::cout << "[" << cfgIn.label << "] Rej 1/eff_pi osiaga eff_mu do: " << minMuPi
             << " (punktow: " << idxRejPi << ")\n";

   // Pogrubione linie (width = 3) dla czytelności na slajdach
   auto styleSolid = [&](TGraph* g) {
      g->SetLineColor(cfgIn.color);
      g->SetLineWidth(3);
      g->SetLineStyle(1);
   };
   auto styleDashed = [&](TGraph* g) {
      g->SetLineColor(cfgIn.color);
      g->SetLineWidth(3);
      g->SetLineStyle(2);
   };

   styleSolid(out.gOneMinusEffE);
   styleDashed(out.gOneMinusEffPi);

   styleSolid(out.gRejE);
   styleDashed(out.gRejPi);

   styleSolid(out.gRocE);
   styleDashed(out.gRocPi);

   return out;
}

void StyleMultiGraph(TMultiGraph* mg, const char* title, const char* xTitle, const char* yTitle,
                     double xMin = 0.5, double xMax = 1.0)
{
   mg->SetTitle(title);
   mg->Draw("AL");

   auto* ax = mg->GetXaxis();
   auto* ay = mg->GetYaxis();

   ax->SetTitle(xTitle);
   ay->SetTitle(yTitle);
   ax->SetLimits(xMin, xMax);

   // Większe czcionki osi i etykiet
   ax->SetTitleSize(0.052);
   ay->SetTitleSize(0.052);
   ax->SetLabelSize(0.045);
   ay->SetLabelSize(0.045);

   ax->SetTitleOffset(1.15);
   ay->SetTitleOffset(1.25);
}

// Rysuje etykietę ATLAS Internal + MC Simulation w lewym górnym rogu
void DrawAtlasLabel(double x = 0.16, double y = 0.86)
{
   TLatex lat;
   lat.SetNDC();
   lat.SetTextFont(42);

   lat.SetTextSize(0.044);
   lat.DrawLatex(x, y, "#font[72]{ATLAS} #font[52]{Internal}");

   lat.SetTextSize(0.038);
   lat.DrawLatex(x, y - 0.052, "MC Simulation");
}
// Rysuje cięcia kinematyczne przez osobny TLatex
void DrawSelectionLabel(double x = 0.17, double y = 0.75)
{
   TLatex cutLat;
   cutLat.SetNDC();
   cutLat.SetTextFont(42);
   cutLat.SetTextSize(0.036);

   cutLat.DrawLatex(x, y, "p_{T}^{ll} < 0.2");
   cutLat.DrawLatex(x, y - 0.05, "2.5 < m_{ll} < 3.5");
}
TLegend* MakeLegend(double x1, double y1, double x2, double y2)
{
   auto* leg = new TLegend(x1, y1, x2, y2);
   leg->SetBorderSize(0);
   leg->SetFillStyle(0);
   leg->SetTextFont(42);
   leg->SetTextSize(0.038);
   return leg;
}

void PlotROC()
{
   gROOT->SetBatch(kTRUE);
   gStyle->SetOptStat(0);
   gStyle->SetPadTickX(1);
   gStyle->SetPadTickY(1);
   gStyle->SetPadLeftMargin(0.14);
   gStyle->SetPadBottomMargin(0.13);
   gStyle->SetPadTopMargin(0.06);
   gStyle->SetPadRightMargin(0.04);

   std::vector<ClassifierInput> models = {
      {
         "RF",
         "Plots/TestingControl/RF/HistogramsMC_mumu.root",
         "Plots/TestingControl/RF/HistogramsMC_ee.root",
         "Plots/TestingControl/RF/HistogramsMC_pipi.root",
         kRed + 1, 20
      },
      {
         "XGB",
         "Plots/TestingControl/XGB/HistogramsMC_mumu.root",
         "Plots/TestingControl/XGB/HistogramsMC_ee.root",
         "Plots/TestingControl/XGB/HistogramsMC_pipi.root",
         kBlue + 1, 21
      }
   };

   TMultiGraph* mg1m  = new TMultiGraph();
   TMultiGraph* mgRej = new TMultiGraph();
   TMultiGraph* mgRoc = new TMultiGraph();

   TLegend* leg1m  = MakeLegend(0.16, 0.5, 0.56, 0.7);
   TLegend* legRej = MakeLegend(0.16, 0.5, 0.56, 0.7);
   TLegend* legRoc = MakeLegend(0.16, 0.54, 0.56, 0.78);

   int loaded = 0;
   for (const auto& m : models) {
      RocCurves c = BuildCurves(m, 0.5);
      if (!c.gOneMinusEffE) continue;
      ++loaded;

      mg1m->Add(c.gOneMinusEffE, "L");
      mg1m->Add(c.gOneMinusEffPi, "L");
      leg1m->AddEntry(c.gOneMinusEffE,  (m.label + ": 1 - #varepsilon_{e}").c_str(),  "l");
      leg1m->AddEntry(c.gOneMinusEffPi, (m.label + ": 1 - #varepsilon_{#pi}").c_str(), "l");

      mgRej->Add(c.gRejE, "L");
      mgRej->Add(c.gRejPi, "L");
      legRej->AddEntry(c.gRejE,  (m.label + ": 1/#varepsilon_{e}").c_str(),  "l");
      legRej->AddEntry(c.gRejPi, (m.label + ": 1/#varepsilon_{#pi}").c_str(), "l");

      mgRoc->Add(c.gRocE, "L");
      mgRoc->Add(c.gRocPi, "L");
      legRoc->AddEntry(c.gRocE,  (m.label + ": #varepsilon_{e}").c_str(),  "l");
      legRoc->AddEntry(c.gRocPi, (m.label + ": #varepsilon_{#pi}").c_str(), "l");
   }

   if (loaded == 0) {
      std::cerr << "[ERROR] Nie udalo sie wczytac zadnego kompletu plikow. Sprawdz sciezki w 'models'.\n";
      return;
   }

   // --- Canvas 1: eff(mu) vs 1 - eff(e) oraz 1 - eff(pi) ---
   TCanvas* c1 = new TCanvas("c_1minus_eff", "1 - eff vs eff(mu)", 900, 680);
   c1->SetGrid();
   StyleMultiGraph(mg1m, "", "Muon efficiency, #varepsilon_{#mu}", "1 - #varepsilon_{bkg}", 0.5, 1.0);
   mg1m->SetMinimum(0.0);
   mg1m->SetMaximum(1.02);
   DrawAtlasLabel(0.72, 0.87);
   DrawSelectionLabel(0.58, 0.79);
   leg1m->Draw();
   c1->SaveAs("Plots/TestingControl/ROC/compare_1minus_eff.pdf");
   c1->SaveAs("Plots/TestingControl/ROC/compare_1minus_eff.png");

   // --- Canvas 2: Odrzucenie 1/eff na skali log ---
   TCanvas* c2 = new TCanvas("c_rejection", "Rejection vs eff(mu)", 900, 680);
   c2->SetLogy();
   c2->SetGrid();
   StyleMultiGraph(mgRej, "", "Muon efficiency, #varepsilon_{#mu}", "Background rejection, 1/#varepsilon_{bkg}", 0.5, 1.0);
   DrawAtlasLabel(0.72, 0.87);
   DrawSelectionLabel(0.18, 0.78);
   legRej->Draw();
   c2->SaveAs("Plots/TestingControl/ROC/compare_rejection_log.pdf");
   c2->SaveAs("Plots/TestingControl/ROC/compare_rejection_log.png");

   // --- Canvas 3: ROC (eff_mu vs eff_e oraz eff_pi) ---
   TCanvas* c3 = new TCanvas("c_roc", "ROC e vs mu", 900, 680);
   c3->SetGrid();
   StyleMultiGraph(mgRoc, "", "Muon efficiency, #varepsilon_{#mu}", "Background efficiency, #varepsilon_{bkg}", 0.5, 1.0);
   DrawAtlasLabel(0.72, 0.87);
   DrawSelectionLabel(0.58, 0.79);

   legRoc->Draw();
   c3->SaveAs("Plots/TestingControl/ROC/compare_roc_emu.pdf");
   c3->SaveAs("Plots/TestingControl/ROC/compare_roc_emu.png");


   // --- Zapis wykresów do pliku ROOT ---
   TFile outRoot("Plots/TestingControl/ROC/ROC_Comparison.root", "RECREATE");
   mg1m->Write("mg_1minus_eff");
   mgRej->Write("mg_rejection_log");
   mgRoc->Write("mg_roc_emu");
   c1->Write();
   c2->Write();
   c3->Write();
   outRoot.Close();
}