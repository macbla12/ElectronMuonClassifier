#include "TCanvas.h"
#include "TFile.h"
#include "TH1.h"
#include "TLegend.h"
#include "TROOT.h"
#include "TString.h"
#include "TStyle.h"

#include <iostream>
#include <string>
#include <vector>

struct SampleConfig {
    std::string filename;
    std::string label;
    int color;
    int marker;
};

void Plot_Classifier() {
    gROOT->SetBatch(kTRUE);  // tryb wsadowy — bez okien GUI
    gStyle->SetOptStat(0);    // ukrywa domyślny box ze statystykami

    std::vector<SampleConfig> samples = {
        {"Plots/TestingControl/HistogramsTrueData.root",     "True Data",    kBlack,     20},
        {"Plots/TestingControl/Histograms_SS_TrueData.root",  "SS True Data", kRed + 1,   21},
        {"Plots/TestingControl/HistogramsMC_ee.root",         "MC JPsi->ee",        kBlue,      22},
        {"Plots/TestingControl/HistogramsMC_mumu.root",       "MC JPsi->mumu",    kGreen + 2, 23}
    };

    std::vector<std::string> hist_names = {"discriminant", "discriminant_mean",
        "Dmu_track_fpi0.05", "De_track_fpi0.05", "Dmu_pair_fpi0.05", "De_pair_fpi0.05",
        "Dmu_track_fpi0.20", "De_track_fpi0.20", "Dmu_pair_fpi0.20", "De_pair_fpi0.20"};
    std::string dir_name = "discriminants";  
        
    TCanvas* canvas = new TCanvas(Form("c_Classifier"), "Classifier", 900, 700);
        canvas->SetGrid();
        bool first=true;
    for (const auto& hname : hist_names) {
        canvas->Clear();

        TLegend* legend = new TLegend(0.58, 0.68, 0.88, 0.88);
        legend->SetBorderSize(1);
        legend->SetFillColor(kWhite);
        legend->SetTextSize(0.032);

        std::vector<TFile*> open_files;
        std::vector<std::pair<TH1*, std::string>> hists;
        double max_val = 0.0;

        for (size_t i = 0; i < samples.size(); ++i) {
            const auto& s = samples[i];
            TFile* f = TFile::Open(s.filename.c_str(), "READ");
            if (!f || f->IsZombie()) {
                std::cerr << "[UWAGA] Nie udalo sie otworzyc pliku: " << s.filename << "\n";
                continue;
            }
            open_files.push_back(f);

            std::string path = dir_name + "/" + hname;
            TH1* h = dynamic_cast<TH1*>(f->Get(path.c_str()));
            if (!h) {
                std::cerr << "[UWAGA] Brak obiektu '" << path << "' w pliku " << s.filename << "\n";
                continue;
            }

            TH1* h_clone = dynamic_cast<TH1*>(h->Clone(Form("%s_%zu", hname.c_str(), i)));
            h_clone->SetDirectory(nullptr);
            h_clone->SetLineColor(s.color);
            h_clone->SetLineWidth(2);
            h_clone->SetMarkerColor(s.color);
            h_clone->SetMarkerStyle(s.marker);

            // Opcjonalna normalizacja kształtów:
            // if (h_clone->Integral() > 0) {
            //     h_clone->Scale(1.0 / h_clone->Integral());
            // }

            

            hists.emplace_back(h_clone, s.label);
        }

        if (hists.empty()) {
            std::cerr << "[BLAD] Brak histogramow dla: " << hname << "\n";
            for (TFile* f : open_files) {
                if (f) f->Close();
            }
            continue;
        }

        hists[0].first->SetTitle(Form("%s;%s;Events", hname.c_str(), hname.c_str()));

        for (size_t idx = 0; idx < hists.size(); ++idx) {
            gPad->SetLogy(1);  // Ustawienie osi Y w skali logarytmicznej
            TH1* h = hists[idx].first;
            const std::string& label = hists[idx].second;
            h->Scale(1.0 / h->Integral());  // Normalizacja do 1
            h->SetMaximum(h->GetMaximum() * 100);  // Dodatkowa przestrzeń dla legendy
            const char* draw_opt = (idx == 0) ? "HIST" : "HIST SAME";
            h->Draw(draw_opt);
            legend->AddEntry(h, label.c_str(), "l");
        }

        legend->Draw();
        if(first){
            canvas->SaveAs("Plots/TestingControl/discimantors.pdf[");
            first=false;
        } 
        
        canvas->SaveAs("Plots/TestingControl/discimantors.pdf");
        std::cout << "Zapisano: " << hname << ".pdf\n";
        
        for (TFile* f : open_files) {
            if (f) f->Close();
        }
    }
    canvas->SaveAs("Plots/TestingControl/discimantors.pdf]");
}